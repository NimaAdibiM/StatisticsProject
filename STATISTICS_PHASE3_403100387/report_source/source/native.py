"""Small bindings to the system Pango/Cairo shared libraries, CPython 3."""
from ctypes import CDLL, c_void_p as P, c_double as D, c_int as I, c_char_p as S, byref

cairo = CDLL('libcairo.so.2')
pc = CDLL('libpangocairo-1.0.so.0')


def bind(lib,name,result,*args):
    method=getattr(lib,name)
    method.argtypes=list(args)
    method.restype=result
    return method


def op(name,*args,ret=None):
    return bind(cairo,'cairo_'+name,ret,*args)


class Surface:
    def __init__(self,path,w,h):
        self.ptr=op('pdf_surface_create',S,D,D,ret=P)(path.encode(),w,h)

    def set_metadata(self,k,v):
        op('pdf_surface_set_metadata',P,I,S)(self.ptr,k,v.encode())

    def finish(self):
        op('surface_finish',P)(self.ptr)
        if op('surface_status',P,ret=I)(self.ptr):
            raise OSError('PDF generation failed')
        op('surface_destroy',P)(self.ptr)


class Context:
    def __init__(self,s):
        self.ptr=op('create',P,ret=P)(s.ptr)

    def __getattr__(self,name):
        def draw(*args):
            op(name,P,*([D]*len(args)))(self.ptr,*args)
        return draw

    def pop_group(self):
        return op('pop_group',P,ret=P)(self.ptr)

    def set_source(self,p):
        op('set_source',P,P)(self.ptr,p)
        op('pattern_destroy',P)(p)

    def image(self,path,y,width,W):
        img=op('image_surface_create_from_png',S,ret=P)(str(path).encode())
        w=op('image_surface_get_width',P,ret=I)(img)
        h=op('image_surface_get_height',P,ret=I)(img)
        self.save()
        self.translate((W-width)/2,y)
        self.scale(width/w,width/w)
        op('set_source_surface',P,P,D,D)(self.ptr,img,0,0)
        self.paint()
        self.restore()
        op('surface_destroy',P)(img)
        return h*width/w


def typeset(c,t,x,top,width,size,bold,align,rtl,mid,fontfamily=None,justify=False,draw=True):
    def f(name,*args,ret=None):
        return bind(pc,'pango_'+name,ret,P,*args)
    layout=f('cairo_create_layout',ret=P)(c.ptr)
    ctx=f('layout_get_context',ret=P)(layout)
    f('cairo_context_set_resolution',D)(ctx,72)
    f('context_set_base_dir',I)(ctx,int(rtl))
    f('layout_set_auto_dir',I)(layout,0)
    f('layout_set_alignment',I)(layout,dict(left=0,center=1,right=2)[align])
    f('layout_set_width',I)(layout,round(width*1024))
    f('layout_set_spacing',I)(layout,0)
    if justify: f('layout_set_justify',I)(layout,1)
    f('layout_set_line_spacing',__import__('ctypes').c_float)(layout,0.93)
    font=(fontfamily or ('Noto Sans Arabic' if rtl else 'DejaVu Sans'))+(' Bold' if bold else '')+' '+str(size)
    desc=bind(pc,'pango_font_description_from_string',P,S)(font.encode())
    f('layout_set_font_description',P)(layout,desc)
    f('font_description_free')(desc)
    f('layout_set_text',S,I)(layout,str(t).encode(),-1)
    w,h=I(),I()
    f('layout_get_size',P,P)(layout,byref(w),byref(h))
    n=f('layout_get_line_count',ret=I)(layout)
    if mid and n>1:
        raise ValueError((t,width,'wrapped cell'))
    height=h.value/1024
    if draw:
        c.move_to(x,top-height/2 if mid else top)
        f('cairo_show_layout',P)(c.ptr,layout)
    bind(pc,'g_object_unref',None,P)(layout)
    return height
