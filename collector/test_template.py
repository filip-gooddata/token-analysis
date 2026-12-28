"""Tests for template.html on synthetic data, in headless Chrome. Run: python3 -I collector/test_template.py.

Set CHROME to the browser binary if it is not found; without a browser the tests are skipped."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from urllib.parse import unquote

HERE = os.path.dirname(os.path.abspath(__file__))
MAC_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CHROME = os.environ.get('CHROME') or next(
    filter(None, map(shutil.which, ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'))),
    MAC_CHROME if os.path.exists(MAC_CHROME) else None)

HELPERS = '''
const byId = id => document.getElementById(id);
const press = (host, text) => [...byId(host).querySelectorAll('button')].find(b => b.textContent === text).click();
const segs = () => [...document.querySelectorAll('#chart .seg-r')].map(r => r.getAttribute('aria-label'));
const seg = label => [...document.querySelectorAll('#chart .seg-r')].find(r => r.getAttribute('aria-label').startsWith(label + ':'));
const open = label => seg(label).dispatchEvent(new MouseEvent('click', { bubbles: true }));
const rank = () => [...document.querySelectorAll('#detail .rank button')].map(b => [...b.querySelectorAll('.lb,.vv,.pp')].map(x => x.textContent));
const pick = label => [...document.querySelectorAll('#detail .rank button')].find(b => b.querySelector('.lb').textContent === label).click();
const stat = k => document.querySelector(`#detail [data-k="${k}"] .x`).textContent;
const title = () => document.querySelector('#detail h2').textContent;
const hist = () => [...document.querySelectorAll('#hist .hit')].filter(h => +h.dataset.n)
  .map(h => [h.getAttribute('aria-label').split(':')[0], +h.dataset.n, +h.dataset.x, +(+h.dataset.share).toFixed(4)]);
const histTitle = () => document.querySelector('#hist').closest('section').querySelector('h3').textContent;
'''


def row(day, model, role, billed, execution=None):
    r = [day, model, role, billed, billed / 2, billed / 1e6]
    return r if execution is None else r + [execution]


def leaf(ident, rows, **extra):
    return {'id': ident, 'label': ident, 'basis': 'measured', 'v': rows,
            'h': [[[0, int(r[3] > 0), r[3], r[4], r[5]]] for r in rows], **extra}


def dataset(with_executions=True):
    e = (lambda i: i) if with_executions else (lambda i: None)
    data = {
        'meta': {'pill': 'test', 'size_bin_edges': [100, 1000]},
        'days': {'first': '2026-10-01', 'count': 40},
        'roles': [{'id': 'main', 'label': 'Main'}, {'id': 'sub', 'label': 'Sub'}],
        'models': [{'id': 'opus', 'label': 'Opus', 'provider': 'anthropic'}, {'id': 'gpt', 'label': 'GPT', 'provider': 'openai'}],
        'tree': [
            {'id': 'in', 'label': 'Input', 'children': [
                leaf('files', [row(38, 0, 0, 600, e(2)), row(39, 1, 1, 600, e(2)), row(39, 0, 0, 3000, e(3)),
                               row(39, 0, 0, 100, e(4)), row(39, 0, 0, 50000, e(1)), row(39, 0, 0, 7000, e(0)),
                               row(39, 0, 0, 900, e(6)),
                               # carried rounding: no billed tokens, so not an execution on that day
                               [39, 0, 0, 0, 1, 0.0001] + ([7] if with_executions else [])], fl='A.md'),
                leaf('reads', [row(39, 0, 0, 10, e(3)), row(39, 0, 0, 20, e(6))], xf='A.md')]},
            leaf('out', [row(39, 0, 0, 800, e(2)), row(0, 0, 0, 40000, e(2)), row(39, 0, 0, 500, e(5))]),
        ],
    }
    if with_executions:
        data['executions'] = [['', ''], ['', ''], ['deliver', 'fix-1'], ['deliver', 'fix-2-3'], ['deliver', 'plan'],
                              ['deliver', ''], ['watch', 'fix-1'], ['deliver', 'fix-4']]
    return data


@unittest.skipUnless(CHROME, 'no Chrome or Chromium found')
class TemplateTest(unittest.TestCase):
    def run_page(self, body, data=None):
        """Loads the dashboard, runs the script body and returns what it returns."""
        with open(os.path.join(HERE, 'template.html'), encoding='utf-8') as fh:
            page = fh.read()
        page = page.replace('/*__DATA__*/null', json.dumps(data or dataset()))
        script = ('<pre id="result"></pre><script>{%s let out; try { out = (() => {%s})(); } catch (e) { out = { error: String(e.stack) }; }'
                  'byId("result").textContent = encodeURIComponent(JSON.stringify(out)); }</script></body>' % (HELPERS, body))
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, 'page.html')
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(page.replace('</body>', script))
            dom = subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-sandbox', '--no-first-run', '--window-size=1600,1000',
                                  '--user-data-dir=' + os.path.join(tmp, 'profile'), '--dump-dom', 'file://' + path],
                                 capture_output=True, text=True, timeout=60).stdout
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        found = re.search(r'<pre id="result">(.+?)</pre>', dom)
        self.assertTrue(found, 'the page did not finish')
        out = json.loads(unquote(found[1]))
        self.assertNotIn('error', out if isinstance(out, dict) else {}, out)
        return out

    def test_default_view_is_unchanged_with_and_without_executions(self):
        body = '''const a = segs(), w = document.getElementById('chart').getAttribute('width'); open('Input'); open('files');
          return { a, w, b: segs(), occ: stat('occ'), t: histTitle(), rank: rank().length, xref: !!document.querySelector('.xref') };'''
        old, new = self.run_page(body, dataset(False)), self.run_page(body)
        self.assertEqual(old, new)
        self.assertEqual((new['occ'], new['t'], new['rank'], new['xref']),
                         ('7', 'Size of each occurrence (estimated tokens)', 0, True))
        hidden = "return ['f-view', 'f-steps', 'wf-note'].map(i => getComputedStyle(byId(i)).display);"
        self.assertEqual(self.run_page(hidden, dataset(False)), ['none'] * 3)
        self.assertEqual(self.run_page(hidden)[1:], ['none'] * 2)
        reserved = dict(dataset(), executions=[['', ''], ['', '']])
        self.assertEqual(self.run_page(hidden, reserved), ['none'] * 3)

    def test_workflows_and_steps_are_ranked_by_share(self):
        out = self.run_page('''press('f-view', 'Workflows');
          const o = { top: rank(), total: stat('value'), note: byId('wf-note').textContent };
          pick('deliver'); o.steps = rank(); o.title = title(); o.bars = segs();
          press('f-steps', 'Exact step names'); o.kept = title(); o.exact = rank();
          return o;''')
        self.assertEqual(out['top'], [['deliver', '5.6K', '86%'], ['watch', '920', '14%']])
        self.assertEqual(out['total'], '6.5K')
        self.assertEqual(out['note'], 'Not included: 50.0K outside workflows, 7.0K with unknown workflow attribution.')
        self.assertEqual(out['steps'], [['fix', '5.0K', '89%'], ['Unknown step', '500', '8.9%'], ['plan', '100', '1.8%']])
        self.assertEqual(out['title'], 'deliver ›')
        self.assertIn('fix: 5.0K, 89% of deliver', out['bars'])
        self.assertEqual(out['kept'], 'deliver ›')
        self.assertEqual([r[0] for r in out['exact']], ['fix-2-3', 'fix-1', 'Unknown step', 'plan'])

    def test_step_histogram_sums_each_execution_before_binning(self):
        out = self.run_page('''press('f-view', 'Workflows'); open('deliver'); open('fix');
          const o = { n: stat('occ'), t: histTitle(), h: hist(), cats: segs().slice(-2) };
          press('f-range', 'Today'); o.today = hist();
          byId('f-role').value = 'sub'; byId('f-role').dispatchEvent(new Event('change')); o.sub = hist();
          byId('f-role').value = 'all'; byId('f-role').dispatchEvent(new Event('change'));
          setModels(['gpt']); o.gpt = hist(); setModels(['opus', 'gpt']);
          setPeriod(0, LAST); o.all = hist();
          press('f-metric', '$ at API rates'); o.usd = hist();
          return o;''')
        self.assertEqual((out['n'], out['t']), ('2', 'Size of each execution (billed tokens)'))
        # execution 2 spans two days, models, roles and categories: 600 + 600 + 800
        self.assertEqual(out['h'], [['2K–5K tokens each', 2, 5010, 1]])
        self.assertEqual(out['today'], [['1K–2K tokens each', 1, 1400, 0.3175], ['2K–5K tokens each', 1, 3010, 0.6825]])
        self.assertEqual(out['sub'], [['500–1K tokens each', 1, 600, 1]])
        self.assertEqual(out['gpt'], out['sub'])
        self.assertEqual(out['all'], [['2K–5K tokens each', 1, 3010, 0.0669], ['20K–50K tokens each', 1, 42000, 0.9331]])
        self.assertEqual([h[:2] for h in out['usd']], [['$0.002–$0.005 each', 1], ['$0.02–$0.05 each', 1]])
        self.assertEqual(out['cats'], ['Input: 4.2K, 84% of fix', 'out: 800, 16% of fix'])

    def test_categories_below_a_step_keep_occurrences_and_cross_references(self):
        out = self.run_page('''press('f-view', 'Workflows'); open('watch'); open('fix'); open('Input'); open('files');
          const o = { value: stat('value'), occ: stat('occ'), t: histTitle(), x: document.querySelector('.xref').firstChild.textContent };
          document.querySelector('.xref button').click(); o.to = title(); o.path = document.querySelector('.dpath').textContent;
          press('f-view', 'Token categories'); o.back = title();
          return o;''')
        self.assertEqual((out['value'], out['occ'], out['t']), ('900', '1', 'Size of each occurrence (estimated tokens)'))
        self.assertIn('20 / 1 occurrence ', out['x'])
        self.assertEqual((out['to'], out['path']), ('reads', 'All workflows › watch › fix › Input'))
        self.assertEqual(out['back'], 'All tokens ›')

    def test_numbered_step_names(self):
        self.assertEqual(self.run_page("return ['fix-1', 'fix-1-20', 'v2', 'fix-1b', 'a-1-b', '-1', ''].map(stepGroup);"),
                         ['fix', 'fix', 'v2', 'fix-1b', 'a-1-b', '-1', ''])


if __name__ == '__main__':
    unittest.main()
