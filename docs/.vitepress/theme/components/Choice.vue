<script setup lang="ts">
import { computed, ref } from 'vue'

const props = defineProps<{
  question: string
  options: string[]
  answer: number
  explain?: string
}>()

const picked = ref<number | null>(null)

const isCorrect = computed(() => picked.value === props.answer)

function choose(i: number) {
  picked.value = i
}
</script>

<template>
  <div class="choice">
    <div class="choice-q">{{ question }}</div>
    <div class="choice-list">
      <button
        v-for="(opt, i) in options"
        :key="i"
        type="button"
        class="choice-item"
        :class="{
          correct: picked !== null && i === answer,
          wrong: picked === i && i !== answer
        }"
        @click="choose(i)"
      >
        {{ String.fromCharCode(65 + i) }}. {{ opt }}
      </button>
    </div>
    <div v-if="picked !== null" class="choice-explain">
      <strong>{{ isCorrect ? '答对了。' : '再想想。' }}</strong>
      <span v-if="explain">{{ explain }}</span>
    </div>
  </div>
</template>
