<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { basicSetup, EditorView } from 'codemirror'
import { Compartment, EditorState } from '@codemirror/state'
import { keymap } from '@codemirror/view'
import { python } from '@codemirror/lang-python'
import { lintGutter, linter } from '@codemirror/lint'
import { oneDark } from '@codemirror/theme-one-dark'
import {
  check as pyCheck,
  lint as pyLint,
  loadPackages,
  run as pyRun,
  type TestResult,
} from '../pythonRunner'

const props = withDefaults(
  defineProps<{
    code?: string
    expected?: string
    height?: number
    hint?: string
    title?: string
    packages?: string[]
    tests?: string[]
  }>(),
  {
    code: '# 在这里写代码，然后点「运行」\n',
    height: 220,
    title: '浏览器内 Python 3.12',
  }
)

const { isDark } = useData()

const host = ref<HTMLElement | null>(null)
const mounted = ref(false)
const status = ref<'idle' | 'loading' | 'running' | 'ok' | 'fail' | 'error'>('idle')
const output = ref('')
const message = ref('')
const dirty = ref(false)
const testResults = ref<TestResult[]>([])

let view: EditorView | null = null
const themeComp = new Compartment()

const statusText = computed(() => {
  switch (status.value) {
    case 'loading':
      return '加载运行时'
    case 'running':
      return '运行中'
    case 'ok':
      return '通过'
    case 'fail':
      return '不一致'
    case 'error':
      return '出错'
    default:
      return dirty.value ? '已修改' : '就绪'
  }
})

function normalize(s: string) {
  return s
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((l) => l.replace(/[ \t]+$/g, ''))
    .join('\n')
    .replace(/\n+$/g, '')
}

const pyLinter = linter(
  async (v) => {
    const src = v.state.doc.toString()
    try {
      const diags = await pyLint(src)
      return diags.map((d) => {
        const lineNo = Math.min(Math.max(d.line, 1), v.state.doc.lines)
        const line = v.state.doc.line(lineNo)
        const from = Math.min(line.from + Math.max((d.col || 1) - 1, 0), line.to)
        return {
          from,
          to: line.to,
          severity: 'error' as const,
          message: d.message,
        }
      })
    } catch {
      return []
    }
  },
  { delay: 700 }
)

function buildState(doc: string) {
  return EditorState.create({
    doc,
    extensions: [
      basicSetup,
      python(),
      lintGutter(),
      pyLinter,
      themeComp.of(isDark.value ? oneDark : []),
      EditorView.lineWrapping,
      EditorView.theme({
        '&': {
          fontSize: '14px',
          backgroundColor: 'var(--vp-c-bg)',
        },
        '.cm-scroller': {
          fontFamily: 'var(--vp-font-family-mono)',
          lineHeight: '1.6',
        },
        '.cm-gutters': {
          backgroundColor: 'var(--vp-c-bg-soft)',
          borderRight: '1px solid var(--vp-c-divider)',
        },
        '&.cm-focused': { outline: 'none' },
      }),
      keymap.of([
        {
          key: 'Mod-Enter',
          run: () => {
            void doRun()
            return true
          },
        },
      ]),
      EditorView.updateListener.of((update) => {
        if (update.docChanged) dirty.value = true
      }),
    ],
  })
}

onMounted(() => {
  mounted.value = true
  if (!host.value) return
  view = new EditorView({
    parent: host.value,
    state: buildState(props.code),
  })
})

onBeforeUnmount(() => {
  view?.destroy()
  view = null
})

watch(isDark, (dark) => {
  view?.dispatch({ effects: themeComp.reconfigure(dark ? oneDark : []) })
})

async function doRun() {
  if (!view) return
  status.value = 'loading'
  message.value = '首次运行需要下载 Python 运行时（约 10MB），请稍等…'
  output.value = ''
  testResults.value = []

  const code = view.state.doc.toString()

  try {
    if (props.packages && props.packages.length) {
      message.value = `正在加载依赖：${props.packages.join('、')}…`
      await loadPackages(props.packages)
    }

    if (props.tests && props.tests.length) {
      const res = await pyCheck(code, props.tests)
      output.value = res.stdout
      testResults.value = res.results
      dirty.value = false

      const passed = res.results.filter((r) => r.ok).length
      const allOk = passed === res.results.length

      status.value = allOk ? 'ok' : 'fail'
      message.value = allOk
        ? `全部 ${res.results.length} 项测试通过`
        : `${passed}/${res.results.length} 项通过`
      return
    }

    const res = await pyRun(code)
    output.value = res.stdout

    if (!res.ok) {
      status.value = 'error'
      message.value = res.error || '运行出错'
      return
    }

    dirty.value = false

    if (props.expected !== undefined) {
      if (normalize(res.stdout) === normalize(props.expected)) {
        status.value = 'ok'
        message.value = '通过：输出和预期一致'
      } else {
        status.value = 'fail'
        message.value = '输出和预期不一致，对比下面的「预期输出」'
      }
    } else {
      status.value = 'ok'
      message.value = '运行完成'
    }
  } catch (e: any) {
    status.value = 'error'
    message.value = String(e?.message || e)
  }
}

function reset() {
  if (!view) return
  view.dispatch({
    changes: { from: 0, to: view.state.doc.length, insert: props.code },
  })
  output.value = ''
  message.value = ''
  status.value = 'idle'
  dirty.value = false
}
</script>

<template>
  <div class="cr">
    <div class="cr-bar">
      <span class="cr-title">{{ title }}</span>
      <span class="cr-meta">
        <span v-if="tests && tests.length" class="cr-deps">
          隐藏测试 {{ tests.length }} 项
        </span>
        <span v-if="packages && packages.length" class="cr-deps">
          依赖：{{ packages.join('、') }}
        </span>
        <span class="cr-badge" :data-status="status">{{ statusText }}</span>
      </span>
    </div>

    <pre v-if="!mounted" class="cr-pre cr-ssr">{{ code }}</pre>
    <div ref="host" class="cr-editor" :style="{ height: height + 'px' }"></div>

    <div class="cr-tools">
      <button
        class="cr-btn primary"
        type="button"
        :disabled="status === 'loading' || status === 'running'"
        @click="doRun"
      >
        {{ status === 'loading' || status === 'running' ? '运行中…' : '运行（Ctrl+Enter）' }}
      </button>
      <button class="cr-btn" type="button" @click="reset">重置代码</button>
      <span v-if="hint" class="cr-hint">{{ hint }}</span>
    </div>

    <div v-if="message" class="cr-msg" :data-status="status">{{ message }}</div>

    <div v-if="output" class="cr-block">
      <div class="cr-label">输出</div>
      <pre class="cr-pre">{{ output }}</pre>
    </div>

    <div v-if="status === 'fail' && expected !== undefined && !tests" class="cr-block">
      <div class="cr-label">预期输出</div>
      <pre class="cr-pre">{{ expected }}</pre>
    </div>

    <div v-if="testResults.length" class="cr-block">
      <div class="cr-label">测试结果</div>
      <ul class="cr-tests">
        <li
          v-for="(t, i) in testResults"
          :key="i"
          class="cr-test"
          :class="t.ok ? 'ok' : 'bad'"
        >
          <span class="cr-test-mark">{{ t.ok ? '✓' : '✗' }}</span>
          <span class="cr-test-name">{{ t.name }}</span>
          <div v-if="t.error" class="cr-test-err">{{ t.error }}</div>
        </li>
      </ul>
    </div>
  </div>
</template>
