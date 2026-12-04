"""Optional Windows speech, outside acquisition and control threads."""
import base64
import os
import queue
import subprocess
import threading


class VoiceCues:
    def __init__(self):
        self.messages=queue.Queue(maxsize=3)
        if os.name=='nt':threading.Thread(target=self._run,daemon=True).start()

    def say(self,text):
        if os.name!='nt':return
        try:self.messages.put_nowait(text)
        except queue.Full:pass

    def _run(self):
        while True:
            text=self.messages.get()
            # Base64 encoded script; fixed application phrases, no shell interpolation.
            literal=text.replace("'","''")
            code="Add-Type -AssemblyName System.Speech; $speaker=New-Object System.Speech.Synthesis.SpeechSynthesizer; $speaker.Speak('"+literal+"')"
            encoded=base64.b64encode(code.encode('utf-16-le')).decode('ascii')
            try:
                subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',encoded],
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
            except (OSError,subprocess.TimeoutExpired):pass
