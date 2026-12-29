// Run locally via python -m tests.browser_fixture --suite
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const base = process.argv[2];
async function main() {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || undefined,
    args:['--disable-background-networking','--disable-sync']});
  const page = await browser.newPage({viewport:{width:1400,height:900}});
  const errors = [], source = path => base + path;
  const headers = {'X-PaperAgent':'workspace'};
  const get = async path => (await page.request.get(source(path),{headers})).json();
  const post = async (path,data) => {
    const response = await page.request.post(source(path),{headers,data});
    assert(response.ok(),await response.text());
    return response.json();
  };
  page.setDefaultTimeout(8000);
  const at = selector => page.locator(selector);
  const click = selector => at(selector).click();
  const save = name => process.env.UI && page.screenshot({path:process.env.UI+'/'+name+'.png'});
  try {
    page.on('pageerror', e=>errors.push(e.message));
    await page.route('**/*',route=>route.request().url().startsWith(base+'/') ? route.continue() : route.abort());
    const {job} = await post('/_fixture/comparison');
    await page.goto(base);
    await at('#question:enabled').waitFor();
    await at('#session-list button').filter({hasText:'评估检索效果'}).first().click();
    await at('#conversation article').first().waitFor();
    await click('#edit-session');
    await at('#session-title').fill('阅读材料');
    await click('#session-pin');
    await click('#session-archive');
    await click('#session-edit .primary');
    await at('#session-settings').waitFor({state:'hidden'});
    await click('#archives');
    await at('#session-list button').filter({hasText:'置顶 · 阅读材料'}).waitFor();
    assert.deepEqual(await page.evaluate(async () => {
      const {highlight,searchPattern} = await import('/assets/highlight.js');
      const p = document.createElement('p');
      highlight(p,'😀 ＲＡＧ ﬁrst Straße',searchPattern('first strasse rag'));
      return [...p.querySelectorAll('mark')].map(m=>m.innerText);
    }), ['ＲＡＧ','ﬁrst','Straße']);
    console.log('sessions ok',job);
    await click('#show-library');
    await click('#manage-catalog');
    await at('#catalog input[type=checkbox]').first().check();
    await at('#catalog').getByRole('button',{name:'在读',exact:true}).click();
    await at('#catalog .surface small').filter({hasText:'在读'}).first().waitFor();
    await at('#catalog').getByRole('button',{name:'关闭'}).click();
    console.log('catalog ok');
    const openLong = async ()=>at('.paper-card').filter({hasText:'Long report'}).locator('.open-paper').click();
    await openLong();
    await at('#page-go').fill('77');
    await click('#page-jump');
    await at('#source-page-77 img').waitFor();
    await at('#page-scale').selectOption('125%');
    await click('#pair');
    await at('#companion img[src]').waitFor();
    await click('#pair');
    await click('#draw-figure');
    const sheet = at('#source-page-77 .pdf-sheet');
    await sheet.scrollIntoViewIfNeeded();
    const r = await sheet.boundingBox();
    const clip = await at('#reader-content').boundingBox();
    const x = r.x+50, y = Math.max(r.y,clip.y)+80;
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x+180,y+100);
    await page.mouse.up();
    await at('#region-edit textarea').fill('Ranking observations');
    await click('#region-edit .primary');
    await click('#figures');
    await at('#regions').getByText('Ranking observations').waitFor();
    await at('#regions').getByRole('button',{name:/定位/}).click();
    await at('#source-page-77 .figure-rect').waitFor();
    await save('reader');
    await click('#close-reader');
    await at('.paper-card').filter({hasText:'Passage Retrieval'}).locator('.open-paper').click();
    await at('#reader-tabs button').filter({hasText:'Long report'}).first().click();
    await at('#source-page-77 img').waitFor();
    await click('#close-reader');
    console.log('reader ok');
    assert.deepEqual(await get('/_fixture/usage'), []);
    assert.deepEqual(errors,[]);
  } catch (error) {
    console.error(errors,await at('#notice').textContent({timeout:500}).catch(()=>''));
    await save('error');
    throw error;
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
