/**
 * 浏览器内 Python 3.12 运行器。
 *
 * - Pyodide 0.27.8 = CPython 3.12.7（编译为 WebAssembly）
 * - 运行在 Web Worker，避免长循环卡死页面
 * - 首次调用时才下载运行时（约 10MB + numpy）
 */

const PYODIDE_VERSION = '0.27.8'
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`

const workerSource = `
const INDEX_URL = ${JSON.stringify(INDEX_URL)};

let py = null;
let booting = null;

const LINT_DEF = \`
import json

def __vllm_study_lint(code):
    try:
        compile(code, '<exercise>', 'exec')
        return json.dumps([])
    except SyntaxError as e:
        return json.dumps([{
            'line': e.lineno or 1,
            'col': e.offset or 1,
            'message': e.msg or 'Syntax error',
        }])
\`;

const CHECK_DEF = \`
import json, io, contextlib

def __vs_check(code, tests_json):
    ns = {}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, '<solution>', 'exec'), ns)
    except Exception as e:
        return json.dumps({
            'stdout': out.getvalue(),
            'results': [{'ok': False, 'name': '运行你的代码', 'error': repr(e)}],
        })

    results = []
    for i, t in enumerate(json.loads(tests_json)):
        first = t.strip().splitlines()[0][:80] if t.strip() else ('测试 %d' % i)
        try:
            exec(compile(t, '<test %d>' % i, 'exec'), ns)
            results.append({'ok': True, 'name': first})
        except Exception as e:
            results.append({'ok': False, 'name': first, 'error': repr(e)})
    return json.dumps({'stdout': out.getvalue(), 'results': results})
\`;

function boot() {
  if (!booting) {
    booting = (async () => {
      importScripts(INDEX_URL + 'pyodide.js');
      py = await loadPyodide({ indexURL: INDEX_URL });
      await py.loadPackage('numpy');
      py.runPython(LINT_DEF);
      py.runPython(CHECK_DEF);
      return py;
    })();
  }
  return booting;
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    await boot();

    if (msg.type === 'init') {
      postMessage({ type: 'ready', id: msg.id });
      return;
    }

    if (msg.type === 'lint') {
      py.globals.set('__vs_code', msg.code);
      const raw = py.runPython('__vllm_study_lint(__vs_code)');
      postMessage({ type: 'lint-result', id: msg.id, diagnostics: JSON.parse(raw) });
      return;
    }

    if (msg.type === 'packages') {
      await py.loadPackage(msg.packages);
      postMessage({ type: 'packages-loaded', id: msg.id });
      return;
    }

    if (msg.type === 'check') {
      py.globals.set('__vs_code', msg.code);
      py.globals.set('__vs_tests', JSON.stringify(msg.tests || []));
      const raw = py.runPython('__vs_check(__vs_code, __vs_tests)');
      const parsed = JSON.parse(raw);
      postMessage({
        type: 'check-result',
        id: msg.id,
        stdout: parsed.stdout || '',
        results: parsed.results || [],
      });
      return;
    }

    if (msg.type === 'run') {
      let out = '';
      py.setStdout({ batched: (s) => { out += s; } });
      py.setStderr({ batched: (s) => { out += s; } });
      py.globals.set('__vs_code', msg.code);

      let error = null;
      try {
        await py.runPythonAsync("exec(compile(__vs_code, '<exercise>', 'exec'), {})");
      } catch (err) {
        error = String(err && err.message ? err.message : err);
      }
      postMessage({ type: 'run-result', id: msg.id, ok: !error, stdout: out, error });
      return;
    }
  } catch (err) {
    postMessage({ type: 'fatal', id: msg.id, error: String(err) });
  }
};
`

export interface LintDiag {
  line: number
  col: number
  message: string
}

export interface RunResult {
  ok: boolean
  stdout: string
  error: string | null
}

type Handler = (msg: any) => void

let worker: Worker | null = null
const pending = new Map<number, Handler>()
let seq = 0

function getWorker(): Worker {
  if (worker) return worker

  const blob = new Blob([workerSource], { type: 'application/javascript' })
  worker = new Worker(URL.createObjectURL(blob))

  worker.onmessage = (event: MessageEvent) => {
    const msg = event.data
    const handler = pending.get(msg.id)
    if (handler) {
      pending.delete(msg.id)
      handler(msg)
    }
  }

  worker.onerror = (event: ErrorEvent) => {
    for (const [id, handler] of pending) {
      handler({ type: 'fatal', id, error: event.message || 'Worker 加载失败' })
      pending.delete(id)
    }
  }

  return worker
}

function request(type: string, payload: Record<string, unknown> = {}): Promise<any> {
  const w = getWorker()
  const id = ++seq
  return new Promise((resolve) => {
    pending.set(id, resolve)
    w.postMessage({ type, id, ...payload })
  })
}

/** 预热：下载运行时并加载 numpy */
export function warmup(): Promise<void> {
  return request('init').then(() => undefined)
}

/** 按需加载 Pyodide 预编译包（numpy 已在启动时加载） */
export async function loadPackages(packages: string[]): Promise<void> {
  const res = await request('packages', { packages })
  if (res.type === 'fatal' || res.error) {
    throw new Error(res.error || '依赖加载失败')
  }
}

export interface TestResult {
  ok: boolean
  name: string
  error?: string
}

export interface CheckResult {
  stdout: string
  results: TestResult[]
}

/** 运行用户代码，然后用隐藏测试用例检查 */
export async function check(code: string, tests: string[]): Promise<CheckResult> {
  const res = await request('check', { code, tests })
  if (res.type === 'fatal') {
    return {
      stdout: '',
      results: [{ ok: false, name: '运行环境', error: res.error }],
    }
  }
  return { stdout: res.stdout || '', results: res.results || [] }
}

/** 只做语法检查，不执行 */
export async function lint(code: string): Promise<LintDiag[]> {
  const res = await request('lint', { code })
  if (res.type === 'fatal') throw new Error(res.error)
  return res.diagnostics || []
}

/** 执行代码，返回 stdout 与错误 */
export async function run(code: string): Promise<RunResult> {
  const res = await request('run', { code })
  if (res.type === 'fatal') {
    return { ok: false, stdout: '', error: res.error }
  }
  return {
    ok: !!res.ok,
    stdout: res.stdout || '',
    error: res.error || null,
  }
}

export const PYTHON_VERSION = '3.12.7'
