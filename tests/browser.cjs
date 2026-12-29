// Run through "make check-browser". All page traffic stays on the temporary local server.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');

const base = process.argv[2];
const measureOnly = process.argv.includes('--measure');
const workbench = require('./workbench.cjs');
const library = require('./library.cjs');
const notesCenter = require('./notes.cjs');
const knowledge = require('./knowledge.cjs');
const research = require('./research.cjs');
const sessionDetail = /^\/api\/sessions\/[^/?]+$/;

async function inspectReader(page, requests) {
  await page.locator('#question:enabled').waitFor();
  requests.length = 0;
  await page.waitForTimeout(4200);
  const idleRequests = requests.filter(p => p.startsWith('/api/')).length;
  await page.locator('#show-library').click();
  await page.locator('.paper-card').filter({hasText: 'Long report'}).locator('.open-paper').click();
  const reader = page.locator('#reader-content');
  const stats = () => reader.evaluate(el => ({
    pages: el.querySelectorAll('.source-page').length,
    characters: el.querySelectorAll('.pdf-char').length,
    elements: el.querySelectorAll('*').length
  }));
  async function ready(number) {
    const id = '#source-page-' + number;
    await page.locator(id + ' .pdf-char').first().waitFor({timeout: 15000});
  }
  await Promise.all([ready(1), ready(2)]);
  await page.waitForFunction(() => document.querySelector('#source-page-1 img')?.naturalWidth > 0);
  const first = await stats();
  await reader.evaluate(el => el.scrollTo({top: el.scrollHeight, behavior: 'instant'}));
  await Promise.all([ready(99), ready(100)]);
  const last = await stats();
  console.log(JSON.stringify({idleRequests, first, last}));
  if (measureOnly) return;
  assert.equal(idleRequests, 0);
  assert(first.pages <= 5 && last.pages <= 5);
  assert.equal(await page.locator('#source-page-1').count(), 0);
  assert(!requests.some(p => p.endsWith('/reader')));
  assert(requests.filter(p => p.includes('/reader/pages/')).length <= 10);

  await page.locator('#expand-reader').click();
  await reader.evaluate(el => { el.scrollTop = el.scrollHeight * .5; });
  await ready(51);
  assert((await stats()).pages <= 5);
  assert.equal(await page.locator('#source-page-100').count(), 0);
  // Select in the actual PDF text layer, then check offsets against the displayed quote.
  await page.locator('#source-page-51').evaluate(el => {
    const chars = el.querySelectorAll('.pdf-char');
    getSelection().setBaseAndExtent(chars[0].firstChild, 0, chars[18].firstChild, 1);
  });
  await page.locator('#annotate').click();
  assert((await page.locator('#note-quote').innerText()).includes('Long report page 51'));
  await page.locator('#cancel-note').click();
  await page.locator('#expand-reader').click();
  await page.locator('#close-reader').click();
  await page.locator('#show-chat').click();
}

async function releaseGrounding(page) {
  const response = await page.request.post(base + '/_fixture/continue', {
    headers: {'X-PaperAgent': 'workspace'}
  });
  assert(response.ok());
}

async function ask(page, question) {
  await page.locator('#question').fill(question);
  await page.locator('#send').click();
  await page.locator('.draft-label:visible').waitFor();
}

async function inspectCitations(page, requests) {
  requests.length = 0;
  await ask(page, 'Explain the method');
  assert.equal(await page.locator('#question').inputValue(), '');
  assert.equal(await page.evaluate(() => Object.values(localStorage).includes('Explain the method')), false);
  assert.equal(await page.locator('.save-citation').count(), 0);
  assert.equal(await page.locator('.copy-actions').count(), 0);
  assert.equal(await page.locator('button.citation').count(), 0);
  await releaseGrounding(page);
  await page.locator('button.citation').first().waitFor();
  assert.equal(await page.locator('.draft-label:visible').count(), 0);
  assert.deepEqual(await page.locator('button.citation').allTextContents(), ['[1]', '[1]']);
  await workbench.answer(page, base);
  for (let n = 1; n <= 2; n++) {
    const expected = n === 1 ? 'training' : 'evaluation';
    const claim = n === 1 ? '第一条' : '第二条';
    await page.locator('button.citation').nth(n - 1).click();
    const marks = page.locator('#source-page-' + n + ' mark');
    await marks.first().waitFor();
    assert.equal(await page.locator('#source-page-' + (3 - n) + ' mark').count(), 0);
    assert((await marks.allTextContents()).join('').includes(expected));
    if (process.argv.includes('--planned')) {
      const highlight = (await marks.allTextContents()).join('').trim();
      assert.equal(highlight, 'Only ' + expected + ' is discussed in this passage.');
    }
    await page.locator('#close-reader').click();
    await page.locator('.save-citation').nth(n - 1).click();
    await page.locator('#note-dialog').waitFor();
    assert((await page.locator('#note-claim').inputValue()).startsWith(claim));
    assert((await page.locator('#note-quote').innerText()).includes(expected));
    if (process.argv.includes('--planned')) {
      assert(!(await page.locator('#note-quote').innerText()).includes('opening sentence'));
    }
    await page.locator('#save-note').click();
    await page.locator('#note-list li').filter({hasText: claim}).waitFor();
    await page.locator('#close-reader').click();
  }
  assert(!requests.some(p => sessionDetail.test(p)));
  assert(requests.some(p => p.includes('/events')));
  assert(requests.some(p => p.includes('?after=')));
  console.log('Verified draft isolation and two separate page citations and notes');
}

async function inspectRestoredSession(page, requests) {
  await page.reload();
  await page.locator('.reference').first().click();
  await page.locator('#toggle-notes').click();
  const notes = page.locator('#note-list li');
  await notes.first().waitFor();
  assert.equal(await notes.count(), 2);
  await notes.filter({hasText: '第二条'}).getByText('定位', {exact: false}).click();
  await page.locator('#source-page-2 mark').first().waitFor();
  assert.equal(await page.locator('#source-page-1 mark').count(), 0);
  await page.locator('#close-reader').click();

  const original = await page.locator('article.turn').first().elementHandle();
  requests.length = 0;
  // Abort the first stream. The fallback must only probe this job.
  await page.route('**/events?brief=true', route => route.abort(), {times: 1});
  await ask(page, 'Repeat the question');
  assert(requests.some(p => /^\/api\/jobs\/[^/?]+$/.test(p)));
  await page.locator('.turn .cancel-job').click();
  await page.getByText('任务已取消。').waitFor();
  await releaseGrounding(page);
  assert(await original.evaluate(el => el.isConnected));
  assert(requests.some(p => p.includes('?after=') && !p.endsWith('=')));
  assert(!requests.some(p => sessionDetail.test(p)));
  await page.locator('#question:enabled').waitFor();
  await page.locator('#show-library').click();
  page.on('dialog', dialog => dialog.accept());
  await page.locator('#rollback').click();
  await page.getByText('已切换到上一版本', {exact: false}).first().waitFor();
  console.log('Verified session restore, stream recovery, cancellation, delta cursor and rollback');
}

async function inspectProfileShortcut(page) {
  await page.locator('#new-session').click();
  await page.locator('.welcome').waitFor();
  await page.locator('#question').fill('我的研究方向是智能体评测。');
  await page.locator('#send').click();
  const shortcut = page.locator('.turn .profile-shortcut');
  await shortcut.waitFor();
  await page.locator('#question:enabled').waitFor();
  await page.reload();
  await shortcut.click();
  await page.locator('#profile-view #reading-hints:enabled').waitFor();
  assert.equal(await page.locator('#profile-direction').inputValue(), '智能体评测');
  assert.equal(await page.locator('#notice').isVisible(), false);
  console.log('Verified profile update, restored conversation and profile shortcut');
}

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || undefined,
    headless: true, args: ['--disable-background-networking', '--disable-sync']
  });
  try {
    const page = await browser.newPage({viewport: {width: 1400, height: 900}});
    const errors = [], requests = [];
    page.on('request', req => {
      const url = new URL(req.url());
      requests.push(url.pathname + url.search);
    });
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/*', r => r.request().url().startsWith(base + '/') ? r.continue() : r.abort());
    page.setDefaultTimeout(9000);
    await page.goto(base);
    await inspectReader(page, requests);
    if (!measureOnly) {
      await inspectCitations(page, requests);
      await inspectRestoredSession(page, requests);
      await inspectProfileShortcut(page);
      await workbench.navigationAndDrafts(page, base, requests);
      await workbench.storageFailure(browser, base);
      await library(page, base, ask, releaseGrounding);
      await notesCenter(page, base, requests);
      await knowledge(page, base, requests);
      await research(page, base, requests);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
