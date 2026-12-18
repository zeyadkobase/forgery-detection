import server,threading,sys
sys.path.insert(0,'.reader')
from playwright.sync_api import sync_playwright
http=server.HTTPServer(('127.0.0.1',0),server.Handler)
threading.Thread(target=http.serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(channel='msedge',headless=True)
    page=b.new_page()
    page.on('pageerror',lambda e:print(str(e)))
    page.set_default_timeout(9000)
    page.goto('http://127.0.0.1:'+str(http.server_port),wait_until='domcontentloaded')
    for sample,mode in [('Original','detect'),('Edited','detect'),('Edited','explain')]:
        page.get_by_role('button',name=sample,exact=True).click()
        page.click('#i-'+mode)
        with page.expect_response('**/api/detect') as resp:
            page.click('#detectBtn')
        data=resp.value.json()
        page.wait_for_function("document.querySelector('#imgGradcam').naturalWidth>0")
        print(sample,mode,data['score'],page.inner_text('#verdictBadge'))
    page.select_option('#method','compare')
    page.set_input_files('#reference','original.png')
    with page.expect_response('**/api/detect') as resp:
        page.click('#detectBtn')
    assert len(resp.value.json()['boxes'])==6
    page.wait_for_function("document.querySelector('#verdictBadge').textContent==='REVIEW'")
    assert not page.is_visible('#confGrid')
    print('Reference UI passed')
    for method in ['fantasy','casia','documents']:
        if not server.Path(method+'.xml').exists():
            assert page.locator(f'#method option[value="{method}"]').is_disabled()
            continue
        page.select_option('#method',method)
        with page.expect_response('**/api/detect') as resp:
            page.click('#detectBtn')
        data=resp.value.json()
        print(method,data.get('score'),data.get('error'))
        if server.Path(method+'.xml').exists():assert 0<=data['score']<=1
        else:assert 'unavailable' in data['error']
    b.close()


