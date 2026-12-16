import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const SHARED_UI = path.resolve(__dirname, '../packages/adsl-ui/src')

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@adsl/ui/tokens.css': path.join(SHARED_UI, 'tokens.css'),
      '@adsl/ui': path.join(SHARED_UI, 'index.js'),
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5175,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8002',
        changeOrigin: true,
        ws: true,
      },
      '/report': {
        target: 'http://127.0.0.1:8002',
        changeOrigin: true,
      },
    },
  },
})
