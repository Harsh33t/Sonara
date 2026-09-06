import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { fileURLToPath, URL } from 'url'
import fs from 'fs'
import path from 'path'

const rootDir = fileURLToPath(new URL('..', import.meta.url))
const keyPath = path.join(rootDir, 'certs', 'key.pem')
const certPath = path.join(rootDir, 'certs', 'cert.pem')
const hasCerts = fs.existsSync(keyPath) && fs.existsSync(certPath)

// The backend the dev server proxies to. Every route below is written once, against one
// host, because they had drifted: the API port was hard-coded per-route and no longer
// matched the port the server is actually started on, so /rtc and /stream 502'd and the
// call page sat on "connecting" with nothing in the console to say why. One constant,
// overridable with VITE_API_PORT for anyone running the backend somewhere else.
const apiPort = process.env.VITE_API_PORT ?? '8100'
const apiHost = process.env.VITE_API_HOST ?? '127.0.0.1'
const httpTarget = `http://${apiHost}:${apiPort}`
const wsTarget = `ws://${apiHost}:${apiPort}`

const httpRoutes = ['/health', '/analyze', '/calls', '^/call/.*', '/challenge', '/semantic', '/net', '/actions', '/sonara-logo.png', '/kavach-logo.png']
const wsRoutes = ['/stream', '/rtc']

const proxy = {
  ...Object.fromEntries(
    httpRoutes.map((route) => [route, { target: httpTarget, changeOrigin: true }])
  ),
  ...Object.fromEntries(
    wsRoutes.map((route) => [route, { target: wsTarget, ws: true, changeOrigin: true }])
  ),
}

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
    https: hasCerts
      ? {
          key: fs.readFileSync(keyPath),
          cert: fs.readFileSync(certPath),
        }
      : undefined,
    proxy,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'esnext',
    cssMinify: true,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes('node_modules')) {
            if (id.includes('react-dom') || id.includes('react-router-dom') || id.includes('/react/')) {
              return 'vendor-react';
            }
            if (id.includes('motion')) {
              return 'vendor-motion';
            }
            if (id.includes('lucide-react') || id.includes('@tabler')) {
              return 'vendor-icons';
            }
            if (id.includes('ogl')) {
              return 'vendor-ogl';
            }
            return 'vendor';
          }
        },
      },
    },
    chunkSizeWarningLimit: 600,
  },
})
