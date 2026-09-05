import { expect, test } from '@playwright/test'

// Fonts are optional; keep UI checks offline without hiding app errors.
test.beforeEach(async ({ page }) => {
  await page.route('https://fonts.googleapis.com/**', route => route.fulfill({ contentType: 'text/css', body: '' }))
})

test('renders v1 UI and shared resource controls without browser errors', async ({ page }) => {
  const errors: string[] = []
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text())
  })
  page.on('pageerror', error => errors.push(error.message))

  await page.goto('/')

  await expect(page.getByText('STUDIO', { exact: true })).toBeVisible()
  await expect(page.getByText('STUDIO — 01', { exact: true })).toHaveCount(0)
  await expect(page.getByText('v1.2.5', { exact: true })).toBeVisible()

  await page.getByRole('button', { name: /Settings/ }).click()
  await expect(page.getByText('Choose where models are downloaded')).toBeVisible()
  await expect(page.locator('#btn-pick-cache-dir')).toBeVisible()
  await expect(page.locator('#select-memory-limit option', { hasText: '75%' })).toHaveCount(1)

  const memory = page.getByLabel('Main memory')
  await expect(memory).toBeVisible()
  await expect(memory).toHaveValue('auto')
  const seventyFiveValue = await memory.locator('option').filter({ hasText: '75%' }).getAttribute('value')
  expect(seventyFiveValue).not.toBeNull()
  await memory.selectOption(seventyFiveValue!)
  await expect(page.getByText('Main memory limit saved')).toBeVisible()

  await page.getByRole('button', { name: /Combine/ }).click()
  await expect(page.getByRole('heading', { name: 'Combine models' })).toBeVisible()
  await page.getByRole('button', { name: /History/ }).click()
  await expect(page.getByRole('heading', { name: /history/i })).toBeVisible()

  expect(errors).toEqual([])
})

test('post-training keeps continuation distinct from full resumption', async ({ page }) => {
  await page.goto('/')
  await page.locator('#tab-train').click()
  await page.getByRole('button', { name: 'Post-train from an existing adapter' }).click()
  await expect(page.getByLabel('Starting point')).toHaveValue('continue')
  await expect(page.getByLabel('Source adapter directory')).toBeVisible()
  await expect(page.getByText('Source adapter', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: /Apply continued SFT preset/ }).click()
  await expect(page.getByLabel('Output Path')).toHaveValue(/runs\/continued-\d+/)
  await page.getByLabel('Performance', { exact: true }).selectOption('safe')
  await expect(page.getByLabel('Performance', { exact: true })).toHaveValue('safe')
  await expect(page.getByLabel('Sequence packing', { exact: true })).toHaveValue('auto')
  await page.getByLabel('Starting point').selectOption('resume')
  await expect(page.getByLabel('Trainer checkpoint directory')).toBeVisible()
  await expect(page.getByText(/Restores weights, optimizer, scheduler, and step counter/)).toBeVisible()
  await page.getByLabel('Starting point').scrollIntoViewIfNeeded()
  await page.screenshot({ path: 'test-results/continuation-125.png', fullPage: true })
})
