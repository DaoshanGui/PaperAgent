const assert = require('node:assert/strict');
const fs = require('node:fs/promises');

async function download(page, format, button = '#download-notes') {
  if (button === '#download-notes') await page.selectOption('#notes-format', format);
  const pending = page.waitForEvent('download');
  await page.click(button);
  const file = await pending;
  assert(file.suggestedFilename().endsWith(format === 'json' ? '.json' : '.md'));
  const text = await fs.readFile(await file.path(), 'utf8');
  return format === 'json' ? JSON.parse(text) : text;
}

async function seedHighlights(page, base) {
  const get = async path => (await page.request.get(base + path)).json();
  const report = (await get('/api/papers')).find(p => p.title.includes('Long report'));
  const path = '/api/papers/' + report.id;
  const manifest = await get(path + '/reader/manifest');
  const {text} = await get(path + '/reader/pages/51?version=' + manifest.document_version);
  for (let i = 1; i <= 21; i++) {
    const comment = i === 21 ? '摘录'.repeat(200) + '段尾命中' : '编号 ' + i;
    const anchors = [{page: 51, start: 0, quote: text.slice(0, 35)}];
    const added = await page.request.post(base + path + '/notes', {
      headers: {'X-PaperAgent': 'workspace'}, data: {anchors, comment}
    });
    assert.equal(added.status(), 201, await added.text());
  }
  return report.id;
}

module.exports = async function notes(page, base, requests) {
  const usage = async () => (await page.request.get(base + '/_fixture/usage')).json();
  const before = await usage();
  const report = await seedHighlights(page, base);
  const cards = page.locator('#center-notes .note-card');
  const count = n => page.getByText('共 ' + n + ' 条', {exact: true}).waitFor();
  const ready = () => page.locator('#center-notes:not([aria-busy]):not([inert])').waitFor();
  requests.length = 0;
  await page.click('#show-chat');
  await page.click('#all-notes');
  await count(23);
  assert.equal(await cards.count(), 20);
  await cards.first().locator('input').check();
  await page.click('#notes-next');
  await page.getByText('2 / 2', {exact: true}).waitFor();
  assert.equal(await cards.count(), 3);
  await cards.last().locator('input').check();
  const selected = await download(page, 'json');
  assert.equal(selected.count, 2);
  assert.equal(selected.papers.length, 2);
  assert(selected.papers[0].notes[0].comment.endsWith('段尾命中'));
  assert.equal(selected.papers[1].notes[0].anchors[0].page, 1);
  await page.check('#notes-select-page');
  assert.match(await page.innerText('#download-notes'), /4 条/);
  await page.selectOption('#notes-paper', report);
  await count(21);
  assert(await page.isHidden('#notes-clear'));
  const all = await download(page, 'markdown');
  assert(all.includes('共 21 条笔记') && all.includes('段尾命中') && all.includes('编号 1\n'));
  assert(!all.includes('第一条结论'));

  await page.click('#notes-more');
  await page.selectOption('#notes-category', {label: '检索'});
  await count(0);
  assert(await page.isDisabled('#download-notes'));
  await page.selectOption('#notes-paper', '');
  await count(2);
  await page.selectOption('#notes-tag', {label: '精读'});
  await page.click('#notes-favorite');
  await page.selectOption('#notes-comment', 'no');
  await page.click('#notes-source [data-source=citation]');
  await page.selectOption('#notes-sort', 'paper');
  await ready();
  assert.equal(await cards.count(), 2);
  assert((await cards.first().innerText()).includes('第一条'));
  const second = cards.filter({hasText: '第二条'});
  await second.locator('.locate-note').click();
  await page.locator('#source-page-2 mark').first().waitFor();
  assert.equal(await page.locator('#source-page-1 mark').count(), 0);
  assert((await page.innerText('#note-list .active-note')).includes('第二条'));
  const paper = await download(page, 'markdown', '#export-notes');
  assert(paper.includes('第 2 页') && !paper.includes('Long report'));
  await page.click('#close-reader');
  await second.locator('.edit-note').click();
  await page.fill('#note-comment', '批注保留');
  await page.click('#save-note');
  await count(1);
  await page.selectOption('#notes-comment', 'yes');
  await cards.filter({hasText: '批注保留'}).waitFor();
  assert((await cards.first().innerText()).includes('第二条'));
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({width, height: 844});
    await page.locator('#sidebar').waitFor({state: width <= 820 ? 'hidden' : 'visible'});
    assert(await page.locator('#notes-view').evaluate(n => n.scrollWidth <= n.clientWidth),
      'Note center overflow at ' + width);
  }
  await page.click('#search-all');
  await page.fill('#finder-query', '段尾命中');
  await page.click('#matches .find-notes');
  await cards.locator('mark').filter({hasText: '段尾命中'}).waitFor();
  await page.getByText('展开全文', {exact: true}).click();
  assert((await cards.first().innerText()).includes('摘录'.repeat(200)));
  await cards.locator('.locate-note').click();
  await page.locator('#source-page-51 mark').first().waitFor();
  await page.click('#close-reader');
  await page.fill('#note-search', '不存在的内容');
  await count(0);
  await page.fill('#note-search', '批注保留');
  await count(1);
  await cards.locator('.remove-note').click();
  await count(0);
  await page.click('#notes-reset');
  await count(22);
  await page.reload();
  await page.click('#show-notes');
  await count(22);
  // Simulate a newer save in another tab while the user's comment is still open.
  const first = cards.first();
  const id = await first.locator('input').inputValue();
  await first.locator('input').check();
  await first.locator('.edit-note').click();
  await page.fill('#note-comment', '尚未提交的批注');
  const updated = await page.request.patch(base + '/api/papers/' + report + '/notes/' + id, {
    headers: {'X-PaperAgent': 'workspace'}, data: {comment: '其他页面已保存'}
  });
  assert.equal(updated.status(), 200);
  await page.click('#save-note');
  await page.locator('#note-error').filter({hasText: '其他页面'}).waitFor();
  assert.equal(await page.inputValue('#note-comment'), '尚未提交的批注');
  await page.click('#cancel-note');
  await first.filter({hasText: '其他页面已保存'}).waitFor();
  await page.selectOption('#notes-sort', 'oldest');
  await ready();
  const edited = await download(page, 'json');
  assert.equal(edited.count, 1);
  assert.equal(edited.papers[0].notes[0].comment, '其他页面已保存');
  assert.deepEqual(requests.filter(url => /\/(reading-link|messages)\b/.test(url)), []);
  assert.deepEqual(await usage(), before);
  console.log('Verified offline note search, filters, edits, conflict recovery, source jumps, pagination, mobile and actual Markdown/JSON downloads. Additional model calls: 0');
};
