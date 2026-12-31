import sys
from PIL import Image,ImageOps,ImageDraw
# grid.py photo x0 y0 x1 y1 step out width
f,x0,y0,x1,y1,s,o,w=sys.argv[1:9]; x0,y0,x1,y1,s,w=map(int,(x0,y0,x1,y1,s,w))
i=ImageOps.exif_transpose(Image.open(f)).convert('RGB').crop((x0,y0,x1,y1)); k=w/(x1-x0); i=i.resize((w,int((y1-y0)*k)),Image.LANCZOS); d=ImageDraw.Draw(i)
for x in range((x0+s-1)//s*s,x1,s): d.line([((x-x0)*k,0),((x-x0)*k,i.size[1])],fill=(0,255,255),width=1); d.text(((x-x0)*k+2,2),str(x),fill='blue',font_size=16,stroke_width=2,stroke_fill='white')
for y in range((y0+s-1)//s*s,y1,s): d.line([(0,(y-y0)*k),(i.size[0],(y-y0)*k)],fill=(0,255,255),width=1); d.text((2,(y-y0)*k+2),str(y),fill='blue',font_size=16,stroke_width=2,stroke_fill='white')
i.save(o,quality=88)
