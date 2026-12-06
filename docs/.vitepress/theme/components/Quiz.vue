<script setup lang="ts">
import { computed, ref } from 'vue'

const props = defineProps<{
  type?: string
  question: string
  /** 需要全部出现的关键词，用于自动判断 */
  keywords?: string[]
  /** 出现任意一个即可的关键词，用于有多种正确写法的答案 */
  anyKeywords?: string[]
  /** 精确答案，用于自动判断 */
  answerKey?: string
}>()

const open = ref(false)
const text = ref('')
const submitted = ref(false)
const correct = ref<boolean | null>(null)
const dialog = ref<null | 'empty' | 'wrong' | 'confirm'>(null)

const hasCheck = computed(
  () =>
    (props.keywords && props.keywords.length > 0) ||
    (props.anyKeywords && props.anyKeywords.length > 0) ||
    !!props.answerKey
)

function normalize(s: string) {
  return s
    .toLowerCase()
    .replace(/\s+/g, '')
    .replace(/[，。；：、,.;:!?！？"'“”‘’()（）\[\]【】]/g, '')
}

const statusText = computed(() => {
  if (!submitted.value) return ''
  if (correct.value === true) return '作答正确'
  if (correct.value === false) return '与参考答案不一致'
  return '已记录作答'
})

function submit() {
  if (!text.value.trim()) return
  submitted.value = true

  if (props.anyKeywords && props.anyKeywords.length) {
    const n = normalize(text.value)
    correct.value = props.anyKeywords.some((k) => n.includes(normalize(k)))
  } else if (props.keywords && props.keywords.length) {
    const n = normalize(text.value)
    correct.value = props.keywords.every((k) => n.includes(normalize(k)))
  } else if (props.answerKey) {
    correct.value = normalize(text.value) === normalize(props.answerKey)
  } else {
    correct.value = null
  }
}

function tryReveal() {
  if (open.value) {
    open.value = false
    return
  }
  if (!submitted.value) {
    dialog.value = 'empty'
    return
  }
  if (correct.value === false) {
    dialog.value = 'wrong'
    return
  }
  if (correct.value === true) {
    open.value = true
    return
  }
  dialog.value = 'confirm'
}

function confirmReveal() {
  open.value = true
  dialog.value = null
}
</script>

<template>
  <div class="quiz">
    <div class="quiz-head">
      <span class="quiz-tag">{{ type === '发散' ? '思考' : '练习' }}</span>
      <span class="quiz-q">{{ question }}</span>
    </div>

    <textarea
      v-model="text"
      class="quiz-input"
      rows="2"
      placeholder="在这里写下你的答案，简短即可"
      @input="submitted = false; correct = null"
    ></textarea>

    <div class="quiz-actions">
      <button class="quiz-submit" type="button" :disabled="!text.trim()" @click="submit">
        提交作答
      </button>
      <button class="quiz-link" type="button" @click="tryReveal">
        {{ open ? '收起答案' : '查看答案' }}
      </button>
      <span
        v-if="statusText"
        class="quiz-status"
        :data-correct="correct === null ? 'none' : correct ? 'yes' : 'no'"
      >
        {{ statusText }}
      </span>
    </div>

    <div v-show="open" class="quiz-a">
      <slot />
    </div>

    <div v-if="dialog" class="quiz-overlay" @click.self="dialog = null">
      <div class="quiz-dialog" role="dialog" aria-modal="true">
        <p v-if="dialog === 'empty'" class="quiz-dialog-text">
          还没有作答。建议先写下自己的答案，再对照参考答案。
        </p>
        <p v-else-if="dialog === 'wrong'" class="quiz-dialog-text">
          你的作答与参考答案不一致。确认要查看答案吗？
        </p>
        <p v-else class="quiz-dialog-text">
          将显示参考答案。确认继续吗？
        </p>

        <div class="quiz-dialog-actions">
          <button class="quiz-dialog-primary" type="button" @click="dialog = null">
            {{ dialog === 'empty' ? '返回作答' : '返回修改' }}
          </button>
          <button class="quiz-dialog-secondary" type="button" @click="confirmReveal">
            仍然查看
          </button>
        </div>
      </div>
    </div>
  </div>
</template>
