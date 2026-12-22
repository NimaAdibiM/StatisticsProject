import csv,json,sys
from pathlib import Path
from native import Context, Surface, typeset
from mathdraw import svg,paint

folder=Path(sys.argv[1])
target=Path(sys.argv[2])
target.parent.mkdir(exist_ok=True,parents=True)
W,H=595.276,841.89
L=17*72/25.4
R=W-L
A=R-L
s=Surface(str(target),W,H)
s.set_metadata(0,'گزارش فاز سوم آمار — نیما ادیبی معتمد')
s.set_metadata(1,'نیما ادیبی معتمد')
c=Context(s)
ink='#2f3430'
teal='#694840'
pale='#eff1ea'
rust='#a55f56'
muted='#5b6059'
stripe='#f8f7f2'
white='#ffffff'
rule='#d1d3ca'
page=0
y=0
audit=[]
heights=[]

def col(color):
    c.set_source_rgb(*(int(color[i:i+2],16)/255 for i in [1,3,5]))

def rect(x,y,w,h,color):
    col(color)
    c.rectangle(x,y,w,h)
    c.fill()

def label(t,x,top,width,size=9.55,bold=False,color=ink,align='right',rtl=True,mid=False,fontfamily=None,justify=False,draw=True):
    col(color)
    return typeset(c,t,x,top,width,size,bold,align,rtl,mid,fontfamily,justify,draw)

def bottom():
    if not page: return
    heights.append(round(y,1))
    label('نیما ادیبی معتمد  •  403100387',L,819,A,7.5,False,'#71766e',mid=True)
    label(f'{page:02d}',L,819,100,9,False,'#714342','left',False,True)
    c.show_page()

def start(title,topic):
    global y,page
    bottom()
    page+=1
    if page==1:
        label('آمار و کاربردهای آن  /  فاز سوم',L,58,A,10,True,'#665f57')
        label('NHANES | 2021–2023',L,58,200,9,False,'#665f57','left',False)
        rect(R-44*72/25.4,89,44*72/25.4,3.5,rust)
        label('۰۱ / استنباط آماری',L,112,A,10,False,'#7c6c66',fontfamily='Noto Kufi Arabic')
        label(title,L,133,A,26.5,True,'#393633',fontfamily='Noto Kufi Arabic')
        label('مقایسهٔ اختلاف مدت خواب و جابه‌جایی نقطهٔ میانی خواب با نمرهٔ PHQ-9',L,179,A,11.7,False,'#5b665a')
        rect(L,220,A,.8,'#c4c5b8')
        label('تهیه‌کننده',R-A/2+3,231,A/2-6,8.2,False,'#787970')
        label('شمارهٔ دانشجویی',L+3,231,A/2-6,8.2,False,'#787970')
        label('نیما ادیبی معتمد',R-A/2+3,250,A/2-6,9.2,True,ink)
        label('403100387',L+3,250,A/2-6,9.2,True,ink,'right',False)
        rect(L,281,A,.8,'#c4c5b8')
        y=291
    else:
        label('آمار و کاربردهای آن / فاز سوم',L,18,A,8,False,'#62685f')
        label('NHANES 2021–2023',L,18,200,8,False,'#62685f','left',False)
        label('گزارش آماری / ۱۴۰۵',L,47,A,7.5,False,'#8a7770')
        y=67+label(title,L,67,A,15.1,True,'#393633',fontfamily='Noto Kufi Arabic')
        rect(L,y+3,A,1.25,rust)
        y+=13

def para(t,size=9.55,color=ink,gap=6.8):
    global y
    y+=label(t,L,y,A,size,False,color,justify=True)+gap

def head(t):
    global y
    y+=3
    y+=label(t,L,y,A,10.1,True,teal,fontfamily='Noto Kufi Arabic')+4.5

def callout(t):
    global y
    h=label(t,L+8,y+7,A-18,8.8,False,ink,justify=True,draw=False)
    rect(L,y,A,h+14,pale)
    rect(R-2.5,y,2.5,h+14,'#69765d')
    label(t,L+8,y+7,A-18,8.8,False,ink,justify=True)
    y+=h+20

def formula(t,size=13):
    global y
    v,w,h=svg(t,size)
    scale=min(1,(A-20)/w)
    w,h=w*scale,h*scale
    bh=max(26,h+13)
    rect(L,y,A,bh,'#f0eee8')
    rect(R-2.3,y,2.3,bh,'#6b7966')
    paint(c,v,L+(A-w)/2,y+(bh-h)/2,w,h)
    y+=bh+8.5

def fig(name,caption,width=A):
    global y
    # Match the phase-II chart treatment while preserving the original chart aspect ratio.
    width=min(width,A)
    y+=c.image((Path(__file__).parent.parent/'figures'/(name+'.png')) if (Path(__file__).parent.parent/'figures'/(name+'.png')).exists() else folder/'figures'/(name+'.png'),y,width,W)+4
    h=label(caption,L+6,y,A-13,7.8,False,'#696c63',justify=True)
    rect(R-1.8,y+2,1.8,max(9,h-3),rust)
    y+=h+7

def grid(headers,rows,widths=None,height=24,size=9.6,fa0=False):
    global y
    widths=widths or [1]*len(headers)
    widths=[A*f/sum(widths) for f in widths]
    size=min(8.6,size*.91)
    for i,row in enumerate([headers]+rows):
        texts=[str(t) for t in row]
        xx=R
        hs=[]
        for t,w in zip(texts,widths,strict=True):
            xx-=w
            rtl=any('؀'<=q<='ۿ' for q in t)
            hs.append(label(t,xx+3,0,w-6,size,not i,ink,'right',rtl,False,draw=False))
        rh=max(max(hs)+3.6,16.9)
        rect(L,y,A,rh,'#eceae2' if not i else stripe if i%2==0 else white)
        if i==0: rect(L,y,A,.75,'#b9a495')
        x=R
        for t,w,h in zip(texts,widths,hs,strict=True):
            x-=w
            rtl=any('؀'<=q<='ۿ' for q in t)
            label(t,x+3,y+(rh-h)/2,w-6,size,not i,'#494843' if not i else ink,'right',rtl)
        rect(L,y+rh-.45,A,.45,rule)
        y+=rh
    y+=7.4

def load(name):
    with open(folder/(name+'.csv'),encoding='utf8') as f:
        return list(csv.DictReader(f))


def row(name,k,field='parameter',case=None):
    rows=[r for r in load(name) if r[field]==k and (case is None or r['case']==case)]
    assert len(rows)==1
    return dict(rows[0],source=name,identifier=(case+'/' if case else '')+k)


def val(r,key='estimate',digits=3,mult=1):
    v=float(r[key])*mult
    ans=f'{v:.{digits}f}' if digits>=0 else f'{v:.2e}'
    audit.append([page,r['source'],r['identifier'],key,mult,digits,ans])
    return ans


def ci(r,digits=3,mult=1,pre=''):
    return '['+val(r,pre+'lo',digits,mult)+', '+val(r,pre+'hi',digits,mult)+']'


def est(k):
    return row('estimates',k)


def sens(k,case):
    return row('sensitivity',k,case=case)


def complete():
    bottom()
    s.finish()
    print('Content bottoms (footer at 794 pt)',heights)
    with open(target.with_suffix('.numbers.csv'),'w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['page','source','row','field','scale','digits','printed'])
        writer.writerows(audit)
    if max(heights)>790 or page!=12:
        raise ValueError('Check page geometry')
