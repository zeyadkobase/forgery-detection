import server as app
import threading, http.client, json, base64
from pathlib import Path

def post(data,mode='image'):
    body=(b'--check\r\nContent-Disposition: form-data; name="mode"\r\n\r\n'+mode.encode()+
          b'\r\n--check\r\nContent-Disposition: form-data; name="file"; filename="test.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'+data+b'\r\n--check--\r\n')
    client=http.client.HTTPConnection('127.0.0.1',service.server_port)
    client.request('POST','/api/v1/analyze',body,{'Content-Type':'multipart/form-data; boundary=check'})
    result=client.getresponse()
    return result.status,json.loads(result.read())

service=app.HTTPServer(('127.0.0.1',0),app.Handler)
threading.Thread(target=service.serve_forever,daemon=True).start()
im=app.Image.open('edited.png')
jpg=app.jpeg(im,93)
assert app.np.asarray(app.ela(app.Image.open(app.BytesIO(jpg)))).shape==(224,224,3)
status,data=post(jpg)
assert status==200 and 0<=data['score']<=1
png=Path('edited.png').read_bytes()
status,data=post(png)
for key in ['ela','gradcam']:
    app.Image.open(app.BytesIO(base64.b64decode(data[key]))).verify()
assert post(b'GIF89a')[0]==415 and post(b'\xff\xd8bad')[0]==400
status,page=post(png,'document')
assert len(page['windows'])==3
assert page['score']==max(app.net.predict(im.crop((int(x),int(y),int(x)+im.width-im.width//2,int(y)+im.height-im.height//2)))[0] for x in app.np.linspace(0,im.width//2,4,dtype=int) for y in app.np.linspace(0,im.height//2,4,dtype=int))
assert abs(type(app.net)().predict(im)[0]-data['score'])<1e-5
print('All six prototype checks passed')

