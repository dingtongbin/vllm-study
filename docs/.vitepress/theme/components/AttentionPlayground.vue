<script setup lang="ts">
import { computed, ref } from 'vue'

const T = ref(4)
const D = ref(4)
const seed = ref(7)
const causal = ref(true)

/** 确定性随机数，保证滑块不动时结果不跳 */
function mulberry32(a: number) {
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rng: () => number) {
  let u = 0
  let v = 0
  while (u === 0) u = rng()
  while (v === 0) v = rng()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

function makeMatrix(rows: number, cols: number, rng: () => number) {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => Math.round(gaussian(rng) * 100) / 100)
  )
}

const data = computed(() => {
  const n = T.value
  const d = D.value
  const rng = mulberry32(seed.value)
  const q = makeMatrix(n, d, rng)
  const k = makeMatrix(n, d, rng)
  const v = makeMatrix(n, d, rng)
  const scale = Math.sqrt(d)

  const scores = q.map((qi) =>
    k.map((kj) => qi.reduce((s, x, idx) => s + x * kj[idx], 0) / scale)
  )

  const masked = scores.map((row, i) =>
    row.map((x, j) => (!causal.value || j <= i ? x : -Infinity))
  )

  const weights = masked.map((row) => {
    const m = Math.max(...row)
    const exps = row.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)))
    const total = exps.reduce((a, b) => a + b, 0)
    return exps.map((e) => e / total)
  })

  const out = weights.map((w) =>
    v[0].map((_, col) => w.reduce((s, wi, idx) => s + wi * v[idx][col], 0))
  )

  return { q, k, v, scores, weights, out, scale }
})

function fmt(m: number[][]) {
  return m
    .map((row) =>
      row.map((x) => (x === -Infinity ? '   -inf' : x.toFixed(2).padStart(6))).join(' ')
    )
    .join('\n')
}

function fmtFixed(m: number[][], digits = 2) {
  return m
    .map((row) => row.map((x) => x.toFixed(digits).padStart(6)).join(' '))
    .join('\n')
}

function reroll() {
  seed.value = Math.floor(Math.random() * 100000)
}
</script>

<template>
  <div class="playground">
    <h4>动手试：改一改，看结果怎么变</h4>

    <div class="pg-row">
      <label class="pg-field">
        <span>token 数 T</span>
        <input v-model.number="T" type="range" min="2" max="6" step="1" />
        <code>{{ T }}</code>
      </label>
      <label class="pg-field">
        <span>维度 D</span>
        <input v-model.number="D" type="range" min="2" max="8" step="1" />
        <code>{{ D }}</code>
      </label>
      <label class="pg-field">
        <span>因果掩码</span>
        <input v-model="causal" type="checkbox" />
      </label>
      <button class="pg-btn" type="button" @click="reroll">换一组数</button>
    </div>

    <div class="pg-label">1. 缩放系数 1/√D = {{ (1 / data.scale).toFixed(3) }}</div>

    <div class="pg-label">2. 打分矩阵 scores = Q·Kᵀ / √D（-inf 表示被掩码挡住）</div>
    <div class="pg-matrix">{{ fmt(data.scores) }}</div>

    <div class="pg-label">3. softmax 后的注意力权重（每一行加起来 = 1）</div>
    <div class="pg-matrix">{{ fmt(data.weights) }}</div>

    <div class="pg-label">4. 输出 out = 权重 · V</div>
    <div class="pg-matrix">{{ fmtFixed(data.out) }}</div>

    <div class="pg-note">
      试试：把 T 拉到 6，看权重矩阵怎么变大；关掉因果掩码，看右上角本来被挡住的位置变成什么。
    </div>
  </div>
</template>
