const assert = require('node:assert/strict');

async function calls(page, base) {
  const response = await page.request.get(base + '/_fixture/usage');
  assert(response.ok());
  return response.json();
}

async function answer(page, base) {
  const before = await calls(page, base);
  assert(before.length > 0);
  const preview = page.locator('#citation-preview');
  const citations = page.locator('button.citation');
  await citations.first().hover();
  await preview.filter({hasText: 'training'}).waitFor();
  assert(!(await preview.innerText()).includes('evaluation'));
  await page.mouse.move(1, 1);
  await page.keyboard.press('Tab');
  await citations.last().focus();
  await preview.filter({hasText: 'evaluation'}).waitFor();
  assert((await preview.innerText()).includes('第 2 页'));
  await page.keyboard.press('Escape');
  await preview.waitFor({state: 'hidden'});
  assert.equal(await page.locator('#reader').isVisible(), false);
  await page.route('**/reader/preview/**', r => r.fulfill({
    status: 409, json: {detail: 'stale'}
  }), {times: 1});
  await citations.first().hover();
  await preview.filter({hasText: '版本已变化'}).waitFor();
  assert(!(await preview.innerText()).includes('training'));
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
  const copy = page.locator('.copy-actions button');
  for (const i of [0, 1, 2]) {
    await copy.nth(i).click();
    await copy.nth(i).filter({hasText: '已复制'}).waitFor();
    const text = await page.evaluate(() => navigator.clipboard.readText());
    assert(text.includes('第一条结论') && text.includes('第二条结论'));
    assert.equal(text.includes('## 参考文献'), i === 2);
    assert.equal(text.includes('第 1、2 页'), i > 0);
    assert(!text.includes('存笔记') && !text.includes('data-citation'));
  }
  await page.locator('#session-metrics-summary').click();
  const metrics = await page.locator('#session-metrics-content').innerText();
  assert(metrics.includes('上下文预算') && metrics.includes('已记录模型调用'));
  await page.keyboard.press('Escape');
  await page.locator('.answer-details > summary').click();
  await page.locator('.usage > summary').click();
  assert.equal(await page.locator('.usage-table tbody tr').count(), before.length);
  await page.locator('.trace > summary').click();
  await page.locator('.stages li').first().waitFor();
  await page.locator('.answer-details > summary').click();
  assert.deepEqual(await calls(page, base), before);
  console.log('Verified versioned previews, copy, trace, usage. Model calls unchanged:', before.length);
}

async function navigationAndDrafts(page, base, requests) {
  const before = await calls(page, base);
  const question = page.locator('#question:enabled');
  const value = async () => question.inputValue();
  const restore = async () => { await page.reload(); await question.waitFor(); };
  const sidebar = page.locator('#sidebar');
  await page.click('#show-chat');
  const example = page.locator('.suggestions button').first();
  await example.click();
  assert((await value()).includes('sample'));
  assert(!(await page.locator('.suggestions').innerText()).includes('Long report'));
  const homeDraft = '未提交的研究问题\n📖 第二行';
  await question.fill(homeDraft);
  await restore();
  assert.equal(await value(), homeDraft);
  await page.route('**/api/sessions', r => {
    if (r.request().method() !== 'POST') return r.continue();
    return r.fulfill({status: 503, json: {detail: '模拟创建失败'}});
  }, {times: 1});
  await page.click('#send');
  await page.locator('#notice').filter({hasText: '模拟创建失败'}).waitFor();
  await restore();
  assert.equal(await value(), homeDraft);
  await page.click('#new-session');
  assert.equal(await value(), '');
  const sessionDraft = '仅给新会话';
  await question.fill(sessionDraft);
  await restore();
  assert.equal(await value(), sessionDraft);
  await page.click('#show-library');
  await page.click('#show-chat');
  assert.equal(await value(), homeDraft);
  assert.equal(await page.locator('#session-list li').first().locator('.has-draft').innerText(), '草稿');
  await page.locator('#session-list button').first().click();
  assert.equal(await value(), sessionDraft);
  const session = await page.evaluate(() => Object.entries(localStorage).find(([,v]) => v === '仅给新会话')[0]);
  await page.click('#delete-session');
  await page.locator('#delete-session').waitFor({state: 'hidden'});
  assert.equal(await value(), homeDraft);
  assert.equal(await page.evaluate(k => localStorage.getItem(k), session), null);

  // The first submission allocates a session. A rejected POST must not eat its draft.
  const attempts = [];
  await page.route('**/messages', route => {
    attempts.push(route.request().postDataJSON());
    return route.fulfill({status: 409, json: {detail: '模拟提交失败'}});
  }, {times: 1});
  await page.click('#send');
  await page.locator('#notice').filter({hasText: '模拟提交失败'}).waitFor();
  assert.deepEqual(attempts, [{question: homeDraft, online_enabled: false}]);
  await restore();
  assert.equal(await value(), homeDraft);
  await page.click('#show-chat');
  assert.equal(await value(), '');
  requests.length = 0;
  await page.keyboard.press('Control+k');
  await page.fill('#finder-query', 'Explain the method');
  await page.keyboard.press('Enter');
  await page.locator('.turn .reference').first().waitFor();
  assert.equal(await value(), '');
  await page.click('#show-chat');
  // Simulate a profile that would ordinarily trigger a model check in the reader.
  await page.route('**/api/profile', async route => {
    const response = await route.fetch();
    const data = await response.json();
    data.reading_hints = data.reading_available = true;
    data.fields.question = {value: '实验设计', revision: 'fixture'};
    await route.fulfill({response, json: data});
  });
  const note = page.locator('#recent-notes .activity-item').filter({hasText: '第二条'});
  await note.click();
  await page.locator('#source-page-2 mark').first().waitFor();
  assert((await page.locator('.active-note').innerText()).includes('evaluation'));
  await page.locator('#start-hints').waitFor();
  await page.waitForTimeout(900);
  assert(!requests.some(p => p.includes('/reading-link')));
  await page.click('#close-reader');
  await page.click('#search-all');
  await page.fill('#finder-query', 'Long report');
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Enter');
  await page.locator('#source-page-1 .pdf-char').first().waitFor();
  await page.locator('#reader-content').evaluate(node => { node.scrollTop = node.scrollHeight; });
  await page.locator('#source-page-100 .pdf-char').first().waitFor();
  await page.click('#close-reader');
  const recent = page.locator('#recent-papers .activity-item').first();
  assert((await recent.innerText()).includes('第 100 页'));
  await restore();
  await recent.click();
  await page.locator('#source-page-100 .pdf-char').first().waitFor();
  await page.click('#close-reader');

  for (const width of [320, 390, 768]) {
    await page.setViewportSize({width, height: 844});
    await sidebar.waitFor({state: 'hidden'});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.click('#toggle-sidebar');
    assert(await sidebar.isVisible());
    assert(await page.locator('#workspace').evaluate(node => node.inert));
    await page.keyboard.press('Escape');
    await sidebar.waitFor({state: 'hidden'});
  }
  await page.setViewportSize({width: 390, height: 844});
  await recent.click();
  const chars = '#source-page-100 .pdf-char';
  await page.locator(chars).first().waitFor();
  const sheetWidth = () => page.locator('#source-page-100 .pdf-sheet').evaluate(node => node.clientWidth);
  const width = await sheetWidth();
  await page.click('#expand-reader');
  assert((await sheetWidth()) > width);
  await page.click('#expand-reader');
  await page.locator(chars).first().waitFor();
  await page.locator(chars).evaluateAll(nodes => {
    getSelection().setBaseAndExtent(nodes[0].firstChild, 0, nodes[19].firstChild, 1);
  });
  await page.click('#ask-selection');
  assert((await value()).includes('Long report page 100'));
  assert(await question.evaluate(node => {
    const r = node.getBoundingClientRect();
    return node === document.activeElement && document.elementFromPoint(r.x + 15, r.y + 15) === node;
  }));
  await restore();
  assert((await value()).includes('Long report page 100'));
  await question.fill('');
  await page.click('#toggle-sidebar');
  await page.click('#show-library');
  await sidebar.waitFor({state: 'hidden'});
  assert(await page.locator('#library-view').isVisible());
  await page.click('#toggle-sidebar');
  await page.click('#show-chat');
  assert.equal(await value(), '');
  assert(!requests.some(p => p.includes('/messages') || p.includes('/reading-link')));
  assert.deepEqual(await calls(page, base), before);
  console.log('Verified local search, home, notes, draft recovery, mobile navigation, PDF resume and selection without model calls');
}

async function storageFailure(browser, base) {
  const page = await browser.newPage();
  try {
    await page.addInitScript(() => {
      Object.defineProperty(window, 'localStorage', {get() { throw new Error('Storage denied'); }});
    });
    await page.route('**/api/papers', route => route.fulfill({json: []}));
    await page.goto(base);
    await page.locator('#question:enabled').fill('临时草稿');
    assert.equal(await page.locator('[data-question]').count(), 0);
    assert((await page.locator('#recent-papers').innerText()).includes('导入第一篇论文'));
    await page.getByText('仅暂存于本页').waitFor();
    await page.locator('#session-list button').first().click();
    await page.click('#show-chat');
    assert.equal(await page.locator('#question:enabled').inputValue(), '临时草稿');
    console.log('Verified in-tab fallback with browser storage disabled');
    const papers = Array.from({length: 15}, (_, i) => ({
      id: 'paper' + i, title: '论文' + i, format: 'pdf', indexed: true, has_original: true
    }));
    await page.route('**/api/papers', route => route.fulfill({json: papers}));
    await page.reload();
    await page.locator('#question:enabled').waitFor();
    await page.click('#search-all');
    await page.getByText('显示更多论文', {exact: true}).click();
    await page.locator('#matches').getByText('论文14', {exact: true}).waitFor();
    assert.equal(await page.locator('#matches .text-link').count(), 0);
  } finally { await page.close(); }
}
module.exports = {answer, navigationAndDrafts, storageFailure};
