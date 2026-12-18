"""Reproducible local E2E run with numbered outcomes and per-case tracebacks."""

import io
import json
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))


class Result(unittest.TextTestResult):
    def startTest(self,test):
        self.started=time.monotonic();super().startTest(test)
    def _row(self,test,state,detail=''):
        self.rows.append({'id':test.id().split('.')[-1],'description':test.shortDescription() or '',
                          'state':state,'elapsed_ms':round((time.monotonic()-self.started)*1000,1),'detail':detail})
    def addSuccess(self,test):super().addSuccess(test);self._row(test,'passed')
    def addFailure(self,test,err):super().addFailure(test,err);self._row(test,'failed',self._exc_info_to_string(err,test))
    def addError(self,test,err):super().addError(test,err);self._row(test,'error',self._exc_info_to_string(err,test))


def main():
    import test_desktop_e2e
    runner=unittest.TextTestRunner(stream=sys.stdout,verbosity=2,resultclass=Result)
    # Allocate rows before execution via a small subclass.
    class Recorded(Result):
        def __init__(self,*a,**kw):super().__init__(*a,**kw);self.rows=[]
    runner.resultclass=Recorded
    r=runner.run(unittest.defaultTestLoader.loadTestsFromModule(test_desktop_e2e))
    out=ROOT/'data/evaluation/desktop';out.mkdir(parents=True,exist_ok=True)
    record={'timestamp':datetime.now().astimezone().isoformat(),'network':False,'real_ui_services_files':True,
            'mocked':['window pixel provider','cloud model'],'count':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'cases':r.rows}
    (out/'e2e-results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if r.wasSuccessful() else 1


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace');sys.exit(main())
