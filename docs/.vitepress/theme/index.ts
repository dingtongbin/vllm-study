import DefaultTheme from 'vitepress/theme'
import type { App } from 'vue'
import './custom.css'

import Quiz from './components/Quiz.vue'
import Choice from './components/Choice.vue'
import AttentionPlayground from './components/AttentionPlayground.vue'
import CodeRunner from './components/CodeRunner.vue'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }: { app: App }) {
    app.component('Quiz', Quiz)
    app.component('Choice', Choice)
    app.component('AttentionPlayground', AttentionPlayground)
    app.component('CodeRunner', CodeRunner)
  },
}
