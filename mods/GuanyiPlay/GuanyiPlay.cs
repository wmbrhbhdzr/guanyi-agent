// Narrow, local-only action port. Observations and all decisions stay in the desktop app.
#nullable enable
using System;
using System.Collections.Generic;
using System.IO.Pipes;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;

namespace GuanyiPlay;

[ModInitializer(nameof(Initialize))]
public static class Bridge
{
    private static int started;
    private static long lastIssued;
    private static readonly string PipeName = "GuanyiPlay.v3." + System.Environment.ProcessId;

    public static void Initialize()
    {
        if (Interlocked.Exchange(ref started, 1) == 0)
            _ = Task.Run(Listen);
    }

    private static async Task Listen()
    {
        while (true)
        {
            try
            {
                using var pipe = new NamedPipeServerStream(PipeName, PipeDirection.InOut, 1,
                    PipeTransmissionMode.Byte, PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
                await pipe.WaitForConnectionAsync().ConfigureAwait(false);
                using var timeout = new CancellationTokenSource(1500);
                var token = timeout.Token;
                var header = new byte[2];
                await pipe.ReadExactlyAsync(header, token).ConfigureAwait(false);
                int length = header[0] | (header[1] << 8);
                if (length is < 2 or > 1024) continue;
                var data = new byte[length];
                await pipe.ReadExactlyAsync(data, token).ConfigureAwait(false);
                using var document = JsonDocument.Parse(data, new JsonDocumentOptions { MaxDepth = 3 });
                var request = document.RootElement.Clone();
                var result = new TaskCompletionSource<byte>(TaskCreationOptions.RunContinuationsAsynchronously);
                // All scene access and at most one action run on the game thread.
                Callable.From(() =>
                {
                    try
                    {
                        result.TrySetResult(token.IsCancellationRequested ? (byte)1 : Play(request));
                    }
                    catch (Exception e)
                    {
                        GD.PrintErr("[GuanyiPlay] ", e.GetType().Name);
                        result.TrySetResult(9);
                    }
                }).CallDeferred();
                byte status = await result.Task.WaitAsync(token).ConfigureAwait(false);
                await pipe.WriteAsync(new byte[] { status }, token).ConfigureAwait(false);
            }
            catch (Exception)
            {
                // A failed or disconnected request is discarded. Never queue a retry.
                await Task.Delay(200).ConfigureAwait(false);
            }
        }
    }

    private static string Name(string s) => s.Trim().TrimEnd('+', '＋');

    // Commands are pulled one by one by the desktop. Nothing keeps playing after it stops.
    // Store identities, never screen coordinates or a queue of future game inputs.
    private sealed class Batch
    {
        public required Guid Session, Id;
        public required CombatId Combat;
        public required int Turn;
        public required CardModel[] Cards;
        public required Creature[] Enemies;
        public readonly HashSet<int> Played = new();
        public CardModel? Last;
        public bool Ending;
    }

    private static Batch? current;
    private const byte Busy = 10, Finished = 11, Replan = 12;

    private static bool MatchesEnemies(Creature[] original, NCombatRoom room, JsonElement alive)
    {
        // The formation may shift after a kill. Match the original objects, even
        // when two enemies have the same name or a summon replaces a dead one.
        if (alive.ValueKind != JsonValueKind.Array || alive.GetArrayLength() != original.Length)
            return false;
        var visible = new HashSet<Creature>(ReferenceEqualityComparer.Instance);
        foreach (var node in room.CreatureNodes)
            if (node.IsVisibleInTree() && node.Entity.IsEnemy && node.Entity.IsAlive)
                visible.Add(node.Entity);
        if (visible.Count == 0) return false;
        for (int i = 0; i < original.Length; i++)
        {
            bool expected = alive[i].GetBoolean();
            if (original[i].IsAlive != expected || visible.Remove(original[i]) != expected)
                return false;
        }
        return visible.Count == 0;
    }

    private static byte Play(JsonElement cmd)
    {
        long issued = cmd.GetProperty("issued").GetInt64();
        long age = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() - issued;
        if (age is < 0 or > 700 || issued <= lastIssued) return 1;
        lastIssued = issued;
        var op = cmd.GetProperty("action").GetString();
        if (op is not ("play_card" or "end_turn" or "settle" or "ended" or "next_turn")) return 1;
        var run = RunManager.Instance;
        if (run.NetService?.Type != NetGameType.Singleplayer) return 2;
        var combat = CombatManager.Instance;
        if (combat.IsOverOrEnding || !combat.IsInProgress || combat.CurrentCombatId is not { } combatId)
        {
            current = null;
            return Finished;
        }
        var room = NCombatRoom.Instance;
        var hand = NPlayerHand.Instance;
        if (room == null || hand == null || combat.IsPaused ||
            NOverlayStack.Instance?.ScreenCount > 0 || NModalContainer.Instance?.OpenModal != null ||
            DisplayServer.WindowGetMode() == DisplayServer.WindowMode.Minimized)
            return 3;
        var player = room.CreatureNodes.Select(n => n.Entity).SingleOrDefault(e => e.IsPlayer)?.Player;
        if (player?.PlayerCombatState is not { } state || player.Creature.CombatState is not { } board)
            return 3;
        var session = Guid.ParseExact(cmd.GetProperty("session").GetString()!, "N");
        var id = Guid.ParseExact(cmd.GetProperty("batch").GetString()!, "N");
        var turn = cmd.GetProperty("turn").GetInt32();
        var offset = cmd.GetProperty("offset").GetInt32();
        var batch = current;
        bool start = cmd.GetProperty("start").GetBoolean();
        if (!start && (batch == null || batch.Session != session || batch.Combat != combatId))
            return Finished;
        bool first = offset == 0 && op is ("play_card" or "end_turn");
        if (!first && (start || batch == null || batch.Id != id || batch.Turn != turn ||
                       batch.Played.Count != offset)) return 1;

        bool leaving = combat.IsPlayerReadyToEndTurn(player) || combat.EndingPlayerTurnPhaseOne ||
                       combat.EndingPlayerTurnPhaseTwo || combat.IsEnemyTurnStarted;
        if (op is "ended" or "next_turn")
        {
            if (!batch!.Ending) return 1;
            if (op == "ended") return leaving || board.RoundNumber != turn ? (byte)0 : Busy;
            if (board.RoundNumber == turn || leaving) return Busy;
        }
        else if (board.RoundNumber != turn || leaving || (!first && batch!.Ending)) return 3;

        if (combat.PlayerActionsDisabled || !combat.IsPartOfPlayerTurn(player) ||
            run.ActionExecutor.IsRunning || !run.ActionQueueSet.IsEmpty || hand.InCardPlay ||
            hand.CurrentMode != NPlayerHand.Mode.Play || !hand.IsVisibleInTree())
            return first ? (byte)3 : Busy;
        if (op == "next_turn") return 0;
        // TryManualPlay can acknowledge a play before the engine removes the card.
        if (!first && batch!.Last is { } last && state.Hand.Cards.Any(c => ReferenceEquals(last, c)))
            return Busy;
        if (op == "settle") return 0;

        if (first)
        {
            if (batch?.Id == id) return 1;
            var cards = hand.ActiveHolders.Where(h => h.IsVisibleInTree())
                .OrderBy(h => h.GlobalPosition.X).Select(h => h.CardModel).ToArray();
            if (cards.Length != cmd.GetProperty("count").GetInt32() ||
                cards.Length != state.Hand.Cards.Count || cards.Any(c => c == null)) return 4;
            var enemies = room.CreatureNodes.Where(n => n.IsVisibleInTree() && n.Entity.IsEnemy && n.Entity.IsAlive)
                .OrderBy(n => n.Hitbox.GetGlobalRect().GetCenter().X).Select(n => n.Entity).ToArray();
            if (enemies.Length != cmd.GetProperty("enemies").GetInt32()) return 6;
            current = batch = new Batch { Id = id, Session = session, Combat = combatId, Turn = turn,
                                          Cards = cards!, Enemies = enemies };
        }
        // A draw, discard, cost change or unexpected kill breaks the rest of this plan.
        if (state.Energy != cmd.GetProperty("energy").GetInt32() ||
            state.Hand.Cards.Count != batch!.Cards.Length - offset ||
            batch.Cards.Where((_, i) => !batch.Played.Contains(i))
                .Any(c => !state.Hand.Cards.Any(live => ReferenceEquals(c, live))) ||
            !MatchesEnemies(batch.Enemies, room, cmd.GetProperty("alive")))
            return first ? (byte)5 : Replan;
        if (op == "end_turn")
        {
            // Do not spend the turn on an unexpected playable card (e.g. a free attack).
            var expected = cmd.GetProperty("hand");
            for (int i = 0; i < batch.Cards.Length; i++)
            {
                var left = batch.Cards[i];
                if (batch.Played.Contains(i) || !left.CanPlay()) continue;
                if (Name(left.Title) != Name(expected[i][0].GetString() ?? "") ||
                    left.EnergyCost.CostsX || expected[i][1].ValueKind != JsonValueKind.Number ||
                    left.EnergyCost.GetResolved() != expected[i][1].GetInt32())
                    return first ? (byte)5 : Replan;
            }
            var button = room.Ui.EndTurnButton;
            if (!button.IsEnabled || !button.IsVisibleInTree()) return first ? (byte)3 : Busy;
            batch.Ending = true;
            button.CallReleaseLogic();
            return 0;
        }
        int index = cmd.GetProperty("index").GetInt32();
        if (index < 0 || index >= batch.Cards.Length || batch.Played.Contains(index)) return 4;
        var card = batch.Cards[index];
        if (hand.ActiveHolders.Any(h => ReferenceEquals(h.CardModel, card) && hand.IsAwaitingPlay(h)))
            return 3;
        if (Name(card.Title) != Name(cmd.GetProperty("card").GetString() ?? "") ||
            card.IsUpgraded != cmd.GetProperty("upgraded").GetBoolean() ||
            card.EnergyCost.CostsX || card.EnergyCost.GetResolved() != cmd.GetProperty("cost").GetInt32())
            return first ? (byte)5 : Replan;
        int target = cmd.GetProperty("target").GetInt32();
        Creature? enemy = null;
        if (card.TargetType == TargetType.AnyEnemy)
        {
            if (target < 0 || target >= batch.Enemies.Length) return 6;
            enemy = batch.Enemies[target];
            if (!enemy.IsAlive || enemy.Name != cmd.GetProperty("enemy").GetString()) return 6;
        }
        else if (target != -1 || card.TargetType is not (TargetType.Self or TargetType.AllEnemies
                                                       or TargetType.RandomEnemy or TargetType.None))
            return 6;
        if (!card.CanPlay() || !card.CanPlayTargeting(enemy)) return first ? (byte)7 : Replan;
        if (!card.TryManualPlay(enemy)) return 8;
        batch.Played.Add(index);
        batch.Last = card;
        return 0;
    }
}
