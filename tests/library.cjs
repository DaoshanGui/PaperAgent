const assert = require('node:assert/strict');

module.exports = async function library(page, base, ask, releaseGrounding) {
  const usage = async () => (await page.request.get(base + '/_fixture/usage')).json();
  const before = await usage();
  const sample = page.locator('.paper-card').filter({hasText: 'sample'});
  const report = page.locator('.paper-card').filter({hasText: 'Long report'});
  const question = page.locator('#question:enabled');
  const draft = '准备在全库提问';
  await page.setViewportSize({width: 1280, height: 800});
  await question.fill(draft);
  await page.check('#online-enabled');
  await page.click('#show-library');
  assert(await report.locator('.pick-paper').isDisabled());
  await sample.locator('.edit-paper').click();
  await page.fill('#edit-category', '  检索  ');
  await page.fill('#edit-tags', 'PDF，精读, pdf');
  await page.press('#edit-tags', 'Enter');
  assert.equal(await page.locator('#tag-editor button').count(), 2);
  await page.fill('#edit-tags', '超'.repeat(33));
  await page.click('#save-editor');
  assert((await page.innerText('#editor-error')).includes('32'));
  await page.fill('#edit-tags', '引文');
  await page.click('#save-editor');
  await page.locator('#paper-editor').waitFor({state: 'hidden'});
  await sample.locator('.favorite-paper').click();
  await sample.locator('.favorite-paper[aria-pressed=true]').waitFor();
  await page.reload();
  await question.waitFor();
  await page.click('#show-library');
  assert.equal(await sample.locator('.category').innerText(), '检索');
  assert.deepEqual(await sample.locator('.tag').allTextContents(), ['#PDF', '#精读', '#引文']);
  await page.click('#filter-favorite');
  assert.equal(await page.locator('.paper-card').count(), 1);
  await page.selectOption('#filter-category', {label: '检索'});
  await page.selectOption('#filter-tag', {label: 'PDF'});
  await page.selectOption('#filter-tag', {label: '引文'});
  await page.fill('#paper-search', 'sample 精读');
  assert.equal(await page.locator('#active-tags button').count(), 2);
  await page.click('#select-filtered');
  assert(await sample.locator('.pick-paper').isChecked());
  await page.selectOption('#filter-status', 'pending');
  assert.equal(await page.locator('.paper-card').count(), 0);
  assert((await page.innerText('#selection-count')).includes('1 篇'));
  await page.click('#reset-filters');
  assert.equal(await page.locator('.paper-card').count(), 2);

  // Index the second paper so an unrestricted tool call would see extra passages.
  await page.click('#rebuild');
  await report.locator('.pick-paper:enabled').waitFor({timeout: 20000});
  await page.fill('#paper-search', 'Long report');
  await report.locator('.pick-paper').check();
  await page.click('#reset-filters');
  assert(await page.isChecked('#select-filtered'));
  await page.click('#selection-count');
  assert.equal(await page.locator('#selected-papers li').count(), 2);
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({width, height: 844});
    await page.locator('#sidebar').waitFor({state: width <= 820 ? 'hidden' : 'visible'});
    const layout = await page.locator('#library-view').evaluate(n => ({
      width: n.clientWidth, content: n.scrollWidth,
      overflow: [...n.querySelectorAll('*')].filter(e => e.getBoundingClientRect().right > innerWidth)
        .map(e => e.id || e.className).slice(0, 10)
    }));
    assert(layout.content <= layout.width, 'library ' + width + ' ' + JSON.stringify(layout));
  }
  const download = page.waitForEvent('download');
  await page.click('#export-papers');
  const file = await download;
  const batch = await require('node:fs/promises').readFile(await file.path(), 'utf8');
  assert.equal((batch.match(/@misc/g) || []).length, 2);
  assert(batch.includes('{{sample}}') && batch.includes('{{Long report}}'));
  await page.click('#ask-papers');
  await page.locator('#scope-summary').filter({hasText: '2 篇'}).waitFor();
  assert(await page.isDisabled('#online-enabled'));
  assert(!(await page.isChecked('#online-enabled')));
  await question.fill('保留两篇的独立草稿');
  await page.click('#change-scope');
  await page.click('#selection-count');
  await page.locator('#selected-papers button').filter({hasText: 'Long report'}).click();
  await page.click('#ask-papers');
  assert.equal(await question.inputValue(), '');
  await page.reload();
  await page.locator('#scope-summary').filter({hasText: 'sample'}).waitFor();
  // The saved scope appears before the asynchronous turn history has restored the home view.
  await question.waitFor();
  assert.equal(await page.locator('#recent-papers .activity-item').count(), 1);
  assert(!(await page.innerText('#chat-view')).includes('Long report'));
  await page.click('#scope-summary');
  assert.equal(await page.locator('#scope-list li').count(), 1);
  await page.click('#scope-summary');
  assert.deepEqual(await usage(), before);
  await ask(page, 'Explain the method');
  await releaseGrounding(page);
  await page.locator('button.citation').first().waitFor();
  const calls = (await usage()).slice(before.length);
  assert.equal(calls.length, 6);
  assert(calls.reduce((a, b) => a + b, 0) <= before.slice(0, 6).reduce((a, b) => a + b, 0));
  assert.equal(await page.locator('.reference').count(), 1);
  await page.reload();
  await page.locator('button.citation').first().waitFor();
  assert((await page.innerText('#scope-summary')).includes('sample'));
  await page.click('#leave-scope');
  assert.equal(await question.inputValue(), draft);
  assert(await page.isChecked('#online-enabled'));
  await page.locator('#session-list button').filter({hasText: '2 篇'}).first().click();
  assert.equal(await question.inputValue(), '保留两篇的独立草稿');
  await page.click('#change-scope');
  await page.click('#clear-selection');
  await page.click('#rollback');
  await report.locator('.pick-paper:disabled').waitFor();
  await page.locator('#session-list button').filter({hasText: '2 篇'}).first().click();
  await page.locator('#scope-summary').filter({hasText: '范围失效'}).waitFor();
  assert(await page.isDisabled('#send'));
  assert.equal(await question.inputValue(), '保留两篇的独立草稿');
  assert.deepEqual(await usage(), [...before, ...calls]);
  console.log('Verified organization, filters, scoped drafts, citations, rollback and mobile library. Scoped payloads:', JSON.stringify(calls));
};
