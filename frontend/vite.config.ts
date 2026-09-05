import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { fileURLToPath, URL } from 'url'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
  ],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/health': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '/analyze': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '/stream': {
        target: 'ws://127.0.0.1:8100',
        ws: true,
        changeOrigin: true,
      },
      '/rtc': {
        target: 'ws://127.0.0.1:8100',
        ws: true,
        changeOrigin: true,
      },
      '/calls': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '^/call/.*/report': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '/challenge': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '/semantic': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
      '/net': {
        target: 'http://127.0.0.1:8100',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
