import ctypes as C
import numpy as np
class XImage(C.Structure):
    _fields_=[('width',C.c_int),('height',C.c_int),('xoffset',C.c_int),('format',C.c_int),('data',C.c_void_p),('byte_order',C.c_int),('bitmap_unit',C.c_int),('bitmap_bit_order',C.c_int),('bitmap_pad',C.c_int),('depth',C.c_int),('bytes_per_line',C.c_int),('bits_per_pixel',C.c_int),('red_mask',C.c_ulong),('green_mask',C.c_ulong),('blue_mask',C.c_ulong)]
class Capture:
    def __init__(self,window,width,height):
        self.lib=C.CDLL('libX11.so.6'); self.lib.XOpenDisplay.argtypes=[C.c_char_p];self.lib.XOpenDisplay.restype=C.c_void_p
        self.display=self.lib.XOpenDisplay(None)
        if not self.display: raise RuntimeError('Cannot open X11 display')
        self.window=window;self.width=width;self.height=height
        self.lib.XGetImage.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_int,C.c_uint,C.c_uint,C.c_ulong,C.c_int];self.lib.XGetImage.restype=C.POINTER(XImage)
        self.lib.XDestroyImage.argtypes=[C.POINTER(XImage)]
        self.lib.XRaiseWindow.argtypes=[C.c_void_p,C.c_ulong];self.lib.XFlush.argtypes=[C.c_void_p]
        self.lib.XRaiseWindow(self.display,self.window);self.lib.XFlush(self.display)
    def grab(self):
        p=self.lib.XGetImage(self.display,self.window,0,0,self.width,self.height,C.c_ulong(-1).value,2)
        if not p: raise RuntimeError('XGetImage failed')
        im=p.contents
        try:
            if im.bits_per_pixel!=32:raise RuntimeError('Expected 32bit display')
            a=np.frombuffer(C.string_at(im.data,im.bytes_per_line*im.height),np.uint8).reshape(im.height,im.bytes_per_line)[:,:im.width*4].reshape(im.height,im.width,4)
            return a[:,:,:3].copy()
        finally:self.lib.XDestroyImage(p)
