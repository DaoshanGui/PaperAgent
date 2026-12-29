const assert = require('node:assert/strict');
const fs = require('node:fs/promises');

module.exports = async function research(page, base, requests) {
  const usage = async () => (await page.request.get(base + '/_fixture/usage')).json();
  const before = await usage();
  assert(!requests.some(path => path.endsWith('/evidence')));
  requests.length = 0;
  const open = page.locator('.found-turn .compare-evidence');
  const dialog = page.locator('#evidence-dialog');
  const snippets = dialog.locator('.evidence-passages');
  const file = async (button, extension) => {
    const saved = page.waitForEvent('download');
    await button.click();
    const result = await saved;
    assert(result.suggestedFilename().endsWith(extension));
    return fs.readFile(await result.path(), 'utf8');
  };

  await open.click();
  await snippets.nth(1).waitFor();
  assert.equal(await dialog.locator('tbody').count(), 1);
  assert.equal(await dialog.locator('.verified').count(), 2);
  for (const [i, word] of ['training', 'evaluation'].entries()) {
    await snippets.nth(i).locator('summary').click();
    const quote = await snippets.nth(i).innerText();
    assert(quote.includes('第 ' + (i + 1) + ' 页'));
    assert(quote.includes(word));
    assert(!quote.includes(i ? 'training' : 'evaluation'));
  }
  await dialog.locator('.copy-citation').click();
  await dialog.locator('#evidence-status').filter({hasText: '已复制'}).waitFor();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'sample');
  await dialog.locator('.citation-detail summary').click();
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({width, height: 735});
    assert(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth));
    assert(await page.locator('#evidence-body').evaluate(el => el.scrollWidth <= el.clientWidth));
  }
  const download = (name, ext) => file(dialog.locator('[data-format=' + name + ']'), ext);
  const markdown = await download('markdown', '.md');
  assert(['第二条结论', 'training', 'evaluation', '第 2 页', '## 参考文献'].every(s => markdown.includes(s)));
  const csv = await download('csv', '.csv');
  assert(csv.includes('第一条结论') && csv.includes('evaluation'));
  const bib = await download('bibtex', '.bib');
  assert.equal((bib.match(/@misc/g) || []).length, 1);
  assert(bib.includes('{{sample}}'));
  await dialog.locator('.read-evidence').last().click();
  await page.locator('#source-page-2 mark').first().waitFor();
  await page.locator('#start-hints').waitFor();
  await page.click('#close-reader');
  await open.click();
  await dialog.locator('.note-evidence').first().click();
  await page.locator('#note-dialog').waitFor();
  assert((await page.inputValue('#note-claim')).includes('第一条'));
  assert((await page.innerText('#note-quote')).includes('training'));
  const savedNote = page.waitForResponse(r => /\/notes$/.test(r.url()) && r.request().method() === 'POST');
  await page.click('#save-note');
  assert.equal((await savedNote).status(), 201);
  await page.click('#close-reader');
  await open.click();
  await snippets.first().waitFor();
  await page.keyboard.press('Escape');
  await dialog.waitFor({state: 'hidden'});

  await page.click('#show-library');
  const single = page.locator('.paper-card').filter({hasText: 'sample'}).locator('.paper-bibtex');
  assert.equal(await file(single, '.bib'), bib);
  await page.check('#select-filtered');
  // The rollback fixture leaves only sample searchable. The other paper still has a bibliography.
  assert.equal(await file(page.locator('#export-papers'), '.bib'), bib);
  const pending = page.locator('.paper-card').filter({hasText: 'Long report'}).locator('.paper-bibtex');
  assert((await file(pending, '.bib')).includes('{{Long report}}'));
  await page.click('#clear-selection');
  // Load an existing three-paper comparison, without a chat request.
  const prepared = await page.request.post(base + '/_fixture/comparison', {
    headers: {'X-PaperAgent': 'workspace'}
  });
  assert(prepared.ok());
  const {job} = await prepared.json();
  await page.reload();
  await page.locator('#question:enabled').waitFor();
  await page.locator('#session-list button').filter({hasText: '评估检索效果'}).click();
  await page.locator('[data-job-id="' + job + '"] .compare-evidence').click();
  await dialog.locator('tbody').nth(2).waitFor();
  assert.equal(await dialog.locator('tbody').count(), 3);
  assert((await dialog.locator('tbody').last().innerText()).includes('尚缺证据'));
  assert.equal(await dialog.locator('.copy-citation').count(), 2);
  const cited = await download('bibtex', '.bib');
  assert(cited.includes('@inproceedings') && cited.includes('@article') && !cited.includes('Hybrid Search'));
  await page.setViewportSize({width: 390, height: 844});
  await snippets.last().locator('summary').click();
  assert.equal(await snippets.last().locator('blockquote').count(), 2);
  await dialog.locator('.note-evidence').last().click();
  await page.locator('#note-dialog').waitFor();
  const quote = await page.innerText('#note-quote');
  assert(quote.includes('training') && quote.includes('evaluation'));
  const posted = page.waitForResponse(r => r.url().endsWith('/notes') && r.request().method() === 'POST');
  await page.click('#save-note');
  assert.equal((await posted).status(), 201);
  await page.click('#close-reader');
  assert.deepEqual(requests.filter(url => /\/(reading-link|messages)\b/.test(url)), []);
  assert.deepEqual(await usage(), before);
  console.log('Verified three-paper comparison, missing evidence, multi-page note, preview, reader and Markdown/CSV/BibTeX downloads. Research model calls: 0');
};
