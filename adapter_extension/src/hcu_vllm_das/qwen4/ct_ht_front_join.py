"""Bounded release of a concurrent CPU encode cohort, one API event loop.
No wait for future arrivals. No cache, tensor, text or request ID retained.
"""
import asyncio

class Wave:
    def __init__(self,loop,cap,deadline,log):
        self.cap=cap;self.deadline=deadline;self.loop=loop;self.log=log
        self.size=0;self.open=True;self.ready=0;self.last=None
        self.done=asyncio.Event();self.timer=None

    def join(self):
        assert self.open and self.size<self.cap
        self.size+=1
        if self.size==self.cap:self.open=False
        return self

    def finish(self,why):
        if self.done.is_set():return
        self.open=False
        if self.timer is not None:self.timer.cancel()
        self.done.set()
        if self.size>1:
            self.log('cohort',size=self.size,ready=self.ready,reason=why,
                     wait_us=round(1e6*(self.loop.time()-self.last)) if self.last is not None else 0)

    async def complete(self):
        if self.done.is_set():return
        self.open=False;self.ready+=1
        if self.size==self.ready:
            self.finish('complete');return
        if self.timer is None:
            self.last=self.loop.time()
            self.timer=self.loop.call_later(self.deadline,self.finish,'deadline')
        await self.done.wait()

class FrontJoin:
    def __init__(self,log,deadline=.075):
        self.current=None;self.last=None;self.log=log;self.deadline=deadline

    def start(self,workers):
        loop=asyncio.get_running_loop();now=loop.time();previous=self.last;self.last=now
        if self.current is not None and self.current.loop is not loop:
            return None
        if self.current is not None and self.current.open:
            return self.current.join()
        # Only the leading wave after a quiet interval can form a cohort.
        # Sustained traffic goes straight through to native admission.
        if previous is not None and now-previous<0.250:return None
        self.current=Wave(loop,workers,self.deadline,self.log)
        return self.current.join()

    async def submit(self,fn,workers,*args):
        wave=self.start(workers)
        try:
            result=await fn(*args)
            if wave is not None:await wave.complete()
            return result
        except BaseException:
            if wave is not None:wave.finish('cancel_or_error')
            raise
