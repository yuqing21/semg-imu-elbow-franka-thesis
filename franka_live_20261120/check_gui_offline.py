"""Initialize the real GUI with networking and voice disabled; no acquisition."""
import tkinter as tk
from unittest.mock import patch
import windows_viewer as viewer


class NoNetwork:
    status='离线界面检查';feedback=None;feedback_received=0.
    def close(self):pass


class Silent:
    def say(self,text):pass


with patch.object(viewer,'Sender',NoNetwork),patch.object(viewer,'VoiceCues',Silent):
    root=tk.Tk();root.withdraw()
    try:
        app=viewer.NetworkViewer(root)
        root.update_idletasks()
        assert app.selected_mapping().mode==viewer.COMBINED
        assert app.selected_mapping().combined_zero==viewer.RELATIVE
        assert app.process is None and app.gt_process is None
        assert app.imu_var.get()==''
        assert '一键' in str(app.start_button['text'])
        assert app.auto_flow is None
        def widget_texts(widget):
            out=[]
            try:out.append(str(widget['text']))
            except tk.TclError:pass
            for child in widget.winfo_children():out.extend(widget_texts(child))
            return out
        assert '相机下垂置零' not in widget_texts(root)
        assert str(app.settings_widgets[2]['state'])=='disabled'
        print('OFFLINE GUI OK; no camera, serial, Bluetooth, network or robot opened')
    finally:root.destroy()
