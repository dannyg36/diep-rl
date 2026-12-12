import { defineConfig } from 'tsup'

export default defineConfig({
  entry: ['src/index.ts', 'src/Headless/main.ts', 'src/Headless/serve.ts'],
  format: ['cjs'],
  target: 'es2021',
  outDir: 'lib',
  clean: true,
  sourcemap: false,
  minify: false,
  skipNodeModulesBundle: true,
  onSuccess: 'npm run check',
  external: ['uWebSockets.js']
})