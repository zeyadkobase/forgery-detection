import sys, os, json, base64, webbrowser
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if not Path('fusion.keras').exists(): sys.path.insert(0,'.deps')
from http.server import BaseHTTPRequestHandler, HTTPServer
from email.parser import BytesParser
from email.policy import default
from PIL import ImageOps
from model import Net, Image, ImageDraw, BytesIO, jpeg, np, ela

class Fusion:
    def __init__(self):
        import tensorflow as tf
        self.tf=tf
        model=tf.keras.models.load_model('fusion.keras',compile=False)
        self.extract=tf.keras.Model(model.input,[layer.input for layer in model.layers if isinstance(layer,tf.keras.layers.GlobalAveragePooling2D)])
        self.head=model.layers[-3:]

    def predict(self,im):
        tf=self.tf
        e=ela(im)
        features=self.extract(np.asarray(e,dtype='f')[None],training=False)
        with tf.GradientTape() as tape:
            tape.watch(features)
            score=tf.concat([tf.reduce_mean(x,(1,2)) for x in features],axis=-1)
            for layer in self.head:
                score=layer(score,training=False)
        grads=tape.gradient(score,features)
        cam=sum(tf.reduce_sum(x*tf.reduce_mean(g,(1,2),keepdims=True),-1) for x,g in zip(features,grads))
        return float(score.numpy()[0,0]),e,tf.nn.relu(cam[0]).numpy()

net=Fusion() if Path('fusion.keras').exists() else Net()
name='Colab fusion' if isinstance(net,Fusion) else 'Synthetic demo CNN'

def encode(im):
    return base64.b64encode(jpeg(im,94)).decode()

def analyze(im,mode):
    w,h=im.size
    view=im.copy()
    view.thumbnail((1200,1200))
    if mode=='image':
        score,e,cam=net.predict(im)
        mask=Image.fromarray((cam/max(float(cam.max()),1e-12)*185).astype('uint8')).resize(view.size,Image.Resampling.BILINEAR)
        view.paste((255,45,0),(0,0,*view.size),mask)
        out=dict(ela=encode(e),gradcam=encode(view))
    else:
        boxes=[]
        for y in np.linspace(0,h//2,4,dtype=int):
            for x in np.linspace(0,w//2,4,dtype=int):
                box=list(map(int,(x,y,x+w-w//2,y+h-h//2)))
                boxes.append(dict(box=box,score=net.predict(im.crop(box))[0]))
        top=sorted(boxes,key=lambda b:-b['score'])[:3]
        score=top[0]['score']
        d=ImageDraw.Draw(view)
        for i,b in reversed(list(enumerate(top))):
            coords=[round(z*view.size[j%2]/im.size[j%2]) for j,z in enumerate(b['box'])]
            color=['#dc2626','#2563eb','#00886a'][i]
            d.rectangle(coords,outline=color,width=4)
            x,y=coords[:2]
            d.rectangle((x,y,x+30,y+30),fill=color)
            d.text((x+7,y+1),str(i+1),fill='white',font_size=23)
        out=dict(windows=top,overlay=encode(view))
    return dict(out,model=name,mode=mode,score=score,decision='REVIEW' if score>=.5 else 'LOW SIGNAL')

def screen(im,mode,ref=None):
    from screening import compare,cv,votes
    if mode=='compare':
        overlay,boxes=compare(im,ref)
        return dict(mode=mode,model='Trusted copy comparison',decision='REVIEW' if boxes else 'NO CHANGE FOUND',
                    score=None,overlay=encode(overlay),boxes=boxes)
    names={'fantasy':'FantasyID','casia':'CASIA v2','documents':'DocTamper'}
    if mode not in names:raise ValueError('Unknown mode')
    if not Path(mode+'.xml').exists():
        raise ValueError(names[mode]+' weights unavailable. Select trusted copy comparison or a different mode.')
    if min(im.size)<160:raise ValueError('Upload a clearer image at least 160 pixels on each side.')
    net=cv.ml.RTrees_load(mode+'.xml')
    threshold=json.loads(Path(mode+'.json').read_text()).get('threshold',.5)
    if mode=='documents':
        w,h=im.size
        size=min(w,h,max(256,max(w,h)//6))
        boxes=[]
        for y in np.linspace(0,h-size,1+int(np.ceil((h-size)*1.5/size)),dtype=int):
            for x in np.linspace(0,w-size,1+int(np.ceil((w-size)*1.5/size)),dtype=int):
                box=list(map(int,(x,y,x+size,y+size)))
                boxes.append(dict(box=box,score=votes(net,im.crop(box).resize((256,256)))))
        top=sorted(boxes,key=lambda a:-a['score'])[:3]
        score=top[0]['score']
        overlay=im.copy()
        draw=ImageDraw.Draw(overlay)
        for b in top:draw.rectangle(b['box'],outline='red',width=4)
        overlay.thumbnail((1200,1200))
        extra=dict(windows=top,overlay=encode(overlay))
    else:
        score=votes(net,im)
        extra=dict(ela=encode(ela(im)))
    return dict(extra,mode=mode,model=names[mode]+' forest',threshold=threshold,score=score,
                decision='INCONCLUSIVE' if mode=='fantasy' else ('REVIEW' if score>=threshold else 'LOW SIGNAL'))

def decode(raw):
    if len(raw)>20*1024**2:raise ValueError('20 MB maximum per file.')
    with Image.open(BytesIO(raw),formats=['JPEG','PNG']) as src:
        if min(src.size)<32 or src.width*src.height>16000000:
            raise ValueError('Use 32 pixels per side or more, up to 16 megapixels.')
        return ImageOps.exif_transpose(src).convert('RGB')

class Handler(BaseHTTPRequestHandler):
    def respond(self,value,status=200,mime='application/json'):
        data=value if isinstance(value,bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ('/','/index.html'):
            page=Path('index.html').read_text(encoding='utf8').replace('__MODEL__',name)
            reports={}
            for key in ['fantasy','casia','documents']:
                if Path(key+'.xml').exists():
                    reports[key]=json.loads(Path(key+'.json').read_text()).get('test',{})
                else:
                    page=page.replace('value="'+key+'"','value="'+key+'" disabled')
            page=page.replace('__REPORTS__',json.dumps(reports))
            return self.respond(page.encode(),200,'text/html; charset=utf-8')
        if self.path in ('/original.png','/edited.png'):
            return self.respond(Path(self.path[1:]).read_bytes(),200,'image/png')
        self.send_error(404)

    def do_POST(self):
        if self.path not in ('/api/detect','/api/v1/analyze'):
            return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=41*1024**2:
                return self.respond(dict(error='Choose a file up to 20 MB.'),413)
            msg=BytesParser(policy=default).parsebytes(b'Content-Type: '+self.headers['Content-Type'].encode()+b'\r\n\r\n'+self.rfile.read(n))
            parts={p.get_param('name',header='content-disposition'):p.get_payload(decode=True) for p in msg.iter_parts()}
            raw=parts.get('file') or parts['image']
            mode=parts.get('mode',b'image').decode()
            if mode not in ('image','document','fantasy','casia','documents','compare'):
                return self.respond(dict(error='Unknown mode.'),400)
            if len(raw)>20*1024**2:
                return self.respond(dict(error='File exceeds 20 MB.'),413)
            if not raw.startswith((b'\xff\xd8',b'\x89PNG')):
                return self.respond(dict(error='Choose a JPEG or PNG.'),415)
            im=decode(raw)
            if mode=='compare' and not parts.get('reference'):
                return self.respond(dict(error='Choose a trusted reference copy.'),400)
            ref=decode(parts['reference']) if mode=='compare' else None
        except ValueError as e:
            return self.respond(dict(error=str(e)),400)
        except Exception:
            return self.respond(dict(error='Missing or unreadable image.'),400)
        try:
            result=analyze(im,mode) if mode in ('image','document') else screen(im,mode,ref)
        except ValueError as e:
            return self.respond(dict(error=str(e)),400)
        except Exception:
            import traceback
            traceback.print_exc()
            return self.respond(dict(error='Model inference failed.'),500)
        self.respond(result)

if __name__=='__main__':
    server=HTTPServer(('127.0.0.1',8765),Handler)
    print(name,'http://127.0.0.1:8765',flush=True)
    if '--open' in sys.argv:
        webbrowser.open('http://127.0.0.1:8765')
    server.serve_forever()



