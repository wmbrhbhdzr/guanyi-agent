"""观弈桌面的颜色、字号和通用导航。"""
import tkinter as tk
import tkinter.font as tkfont
from functools import lru_cache
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

COLORS = {
    "background": "#F6EFE5", "surface": "#FFFBF5", "ink": "#332435",
    "muted": "#76665E", "border": "#E0D2C1", "accent": "#AD412A",
    "accent_hover": "#90321F", "soft": "#F8E4D1", "clay": "#A13C2E",
    "disabled": "#968A81", "selected": "#F5D7BD", "nav": "#2C2032",
    "gold": "#FFCC7F", "pine": "#296753", "leaf": "#E3ECDD",
}
ART = Path(__file__).with_name("art")


@lru_cache(maxsize=4)
def artwork(name):
    with Image.open(ART / name) as source:
        return source.copy()


def picture(master, name, size):
    return ImageTk.PhotoImage(artwork(name).resize(size, Image.Resampling.LANCZOS), master=master)


def icon(master, name, color, size=20):
    """在高分辨率下绘制线条，避免符号在不同系统字体里显示成方框。"""
    im = Image.new("RGBA", (96, 96))
    d = ImageDraw.Draw(im)

    def line(*points):
        d.line([n * 4 for n in points], fill=color, width=7, joint="curve")

    if name == "battle":
        line(3, 3, 7, 4, 19, 16, 16, 19, 4, 7, 3, 3)
        line(13, 20, 20, 13)
        line(18, 18, 22, 22)
        line(13, 8, 17, 4, 21, 3, 20, 7, 16, 11)
        line(4, 13, 11, 20)
        line(2, 22, 10, 14)
    elif name == "book":
        d.rounded_rectangle((16, 10, 80, 87), 9, outline=color, width=7)
        line(5, 17, 19, 17)
        line(9, 3, 9, 11, 12, 9, 15, 11, 15, 3)
    elif name == "report":
        line(3, 3, 3, 21, 22, 21)
        for x, y in ((8, 11), (13, 4), (18, 8)):
            line(x, y, x, 17)
    elif name == "settings":
        for y, x in ((5, 8), (12, 16), (19, 10)):
            line(2, y, x - 2, y)
            line(x + 2, y, 22, y)
            d.ellipse((x*4-10, y*4-10, x*4+10, y*4+10), outline=color, width=6)
    elif name == "overlay":
        d.rounded_rectangle((6, 14, 89, 80), 10, outline=color, width=7)
        d.rounded_rectangle((42, 41, 77, 68), 6, fill=color)
    elif name == "image":
        d.rounded_rectangle((6, 10, 89, 83), 9, outline=color, width=7)
        d.ellipse((20, 22, 39, 41), fill=color)
        line(2, 18, 8, 13, 11, 16, 17, 10, 22, 15)
    elif name == "refresh":
        d.arc((10, 11, 86, 86), -58, 224, fill=color, width=8)
        line(1, 5, 2, 11, 8, 10)
    elif name == "cloud":
        d.arc((5, 32, 45, 75), 90, 270, fill=color, width=7)
        d.arc((22, 14, 75, 68), 195, 360, fill=color, width=7)
        d.arc((52, 35, 91, 75), 270, 450, fill=color, width=7)
        line(6, 18, 18, 18)
    elif name == "local":
        d.rounded_rectangle((5, 8, 91, 69), 10, outline=color, width=7)
        line(12, 17, 12, 21)
        line(6, 21, 18, 21)
    return ImageTk.PhotoImage(im.resize((size, size), Image.Resampling.LANCZOS), master=master)


def icon_button(parent, name, text, command, style="TButton", color=None):
    img = icon(parent, name, color or COLORS["ink"], 18)
    button = ttk.Button(parent, image=img, text="  " + text, compound="left", command=command, style=style)
    button.icon = img
    return button


def install_theme(root):
    c = COLORS
    root.configure(background=c["background"])
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name, root=root).configure(family="Microsoft YaHei UI", size=-14)
    root.option_add("*TCombobox*Listbox.background", c["surface"])
    root.option_add("*TCombobox*Listbox.foreground", c["ink"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["selected"])
    root.option_add("*TCombobox*Listbox.selectForeground", c["ink"])
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=c["background"], foreground=c["ink"],
                    font=("Microsoft YaHei UI", -14), bordercolor=c["border"],
                    lightcolor=c["surface"], darkcolor=c["border"], focuscolor=c["accent"])
    style.configure("TFrame", background=c["background"])
    style.configure("TLabel", background=c["background"], foreground=c["ink"])
    style.configure("Muted.TLabel", foreground=c["muted"])
    style.configure("Surface.TFrame", background=c["surface"])
    style.configure("Surface.TLabel", background=c["surface"])
    style.configure("Hint.TLabel", background=c["surface"], foreground=c["muted"])
    style.configure("Section.TLabel", font=("Microsoft YaHei UI", -18, "bold"), background=c["surface"])
    style.configure("PageTitle.TLabel", font=("Microsoft YaHei UI", -24, "bold"))
    style.configure("Badge.TLabel", background=c["leaf"], foreground=c["pine"], padding=(12, 8))
    style.configure("TButton", width=0, background="#FFF6E7", foreground=c["ink"],
                    padding=(12, 8), borderwidth=1, relief="flat", anchor="center")
    style.map("TButton", background=[("disabled", "#F0EAE1"), ("pressed", c["selected"]),
                                     ("active", c["soft"])], foreground=[("disabled", c["disabled"])])
    for key, bg, hover, fg in (("Primary", c["accent"], c["accent_hover"], "#FFFFFF"),
                               ("Pine", c["pine"], "#1A503F", "#FFFFFF"),
                               ("Nav", "#493449", "#634560", "#FFF4DA")):
        style.configure(key + ".TButton", background=bg, borderwidth=0, padding=(14, 9),
                        font=("Microsoft YaHei UI", -14, "bold"))
        style.map(key + ".TButton", background=[("disabled", "#EAE0D5"), ("active", hover)],
                  foreground=[("disabled", "#887666"), ("!disabled", fg)])
    style.configure("Stop.TButton", foreground=c["clay"], background=c["soft"])
    style.configure("Link.TButton", background=c["surface"], foreground=c["accent"], borderwidth=0, padding=(10, 8))
    style.configure("Surface.TCheckbutton", background=c["surface"])
    style.map("TCheckbutton", background=[("active", c["soft"])])
    style.configure("TEntry", fieldbackground=c["surface"], padding=(8, 7), insertcolor=c["ink"])
    style.configure("TCombobox", fieldbackground=c["surface"], background=c["surface"],
                    arrowcolor=c["accent"], padding=(7, 7))
    style.map("TCombobox", fieldbackground=[("readonly", c["surface"]), ("disabled", "#F0EAE1")],
              selectbackground=[("readonly", c["surface"])], selectforeground=[("readonly", c["ink"])])
    style.configure("TLabelframe", bordercolor=c["border"], borderwidth=1, relief="solid")
    style.configure("TLabelframe.Label", foreground=c["pine"], font=("Microsoft YaHei UI", -14, "bold"))
    style.configure("TNotebook", borderwidth=0, tabmargins=(0, 0, 0, 0), background=c["background"])
    style.layout("Shell.TNotebook.Tab", [])
    style.layout("Shell.TNotebook", [("Notebook.padding", {"sticky": "nswe"})])
    style.configure("TNotebook.Tab", padding=(14, 12), background=c["background"], foreground=c["muted"])
    style.map("TNotebook.Tab", background=[("selected", c["surface"]), ("active", c["soft"])],
              foreground=[("selected", c["accent"]), ("active", c["ink"])])
    style.configure("Treeview", background=c["surface"], fieldbackground=c["surface"],
                    foreground=c["ink"], rowheight=36, borderwidth=0)
    style.configure("Treeview.Heading", background="#F0E3D1", foreground=c["ink"],
                    padding=(5, 8), font=("Microsoft YaHei UI", -14, "bold"))
    style.map("Treeview", background=[("selected", c["selected"])], foreground=[("selected", c["ink"])])
    style.configure("TPanedwindow", background=c["background"])
    style.configure("Vertical.TScrollbar", background=c["border"], troughcolor=c["background"],
                    arrowcolor=c["muted"], borderwidth=0, arrowsize=12)
    return style


def polish_classic_widgets(parent):
    """Style Tk text/list widgets that do not inherit ttk colors."""
    c = COLORS
    if isinstance(parent, (tk.Text, tk.Listbox)):
        parent.configure(background=c["surface"], foreground=c["ink"],
                         selectbackground=c["selected"], selectforeground=c["ink"],
                         relief="flat", borderwidth=0, highlightthickness=1,
                         highlightbackground=c["border"], highlightcolor=c["accent"])
        if isinstance(parent, tk.Text):
            family = tkfont.Font(root=parent, font=parent.cget("font")).actual("family")
            font = ("Consolas", -13) if family.lower() == "consolas" else ("Microsoft YaHei UI", -14)
            parent.configure(font=font, padx=14, pady=12, spacing1=3, spacing3=6, insertbackground=c["ink"])
    for child in parent.winfo_children():
        polish_classic_widgets(child)
