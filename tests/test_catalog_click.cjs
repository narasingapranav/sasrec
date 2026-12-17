// Run with node tests/test_catalog_click.cjs against the local FastAPI dashboard.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const base = 'http://127.0.0.1:8000';
const makeElement = () => ({
  value: '', style: {}, children: [], classList: { add() {}, remove() {} },
  set innerHTML(html) { this.children = []; this.html = html; },
  appendChild(child) { this.children.push(child); }
});

async function testClicks() {
  const html = await (await fetch(base)).text();
  assert.doesNotMatch(html, /id="seqInput"[^>]* value="\d/);
  const elements = {};
  const get = id => elements[id] ??= makeElement();
  get('hourInput').valueAsNumber = 0;
  get('weekdayInput').value = '0';
  get('eventInput').value = 'view';
  const requests = [];
  const ui = {
    document: { getElementById: get, createElement: makeElement },
    window: {}, setTimeout() {},
    async fetch(path, options) {
      if (options) requests.push(JSON.parse(options.body));
      const response = await fetch(base + path, options);
      if (options?.body && JSON.parse(options.body).item_ids.length === 1) {
        await new Promise(resolve => setTimeout(resolve, 200));
      }
      return response;
    }
  };
  vm.runInNewContext(html.split('<script>')[1].split('</script>')[0], ui);
  ui.searchCatalog(1);
  for (let i = 0; i < 100 && !get('catalogResults').children.length; i++) {
    await new Promise(resolve => setTimeout(resolve, 30));
  }
  const [first, second] = get('catalogResults').children[0].children;
  const ids = [first, second].map(el => Number(el.html.match(/ID: (\d+)/)[1]));
  await Promise.all([first.onclick(), second.onclick()]);
  assert.deepEqual(requests[0].item_ids, ids.slice(0, 1));
  assert.deepEqual(requests[1].item_ids, ids);
  assert.deepEqual(requests[1].hours, [0, 0]);
  assert.deepEqual(requests[1].weekdays, [0, 0]);
  assert.ok(get('catalogStatus').textContent.includes(ids.join(' → ')));
  assert.equal(get('recsContainer').children.length, 10);
  console.log(get('catalogStatus').textContent);
  ui.clearHistory();
  assert.equal(get('recsContainer').children.length, 0);
  await second.onclick();
  assert.deepEqual(requests[2].item_ids, ids.slice(1));
  assert.equal(get('recsContainer').children.length, 10);
  console.log(get('catalogStatus').textContent);
  get('seqInput').value = '999999999';
  await ui.runInference();
  assert.match(get('catalogStatus').textContent, /Prediction failed/);
  assert.equal(get('recsContainer').children.length, 0);
}
testClicks().catch(error => { console.error(error); process.exitCode = 1; });
