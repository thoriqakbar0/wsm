import { test, expect } from '@playwright/test';

test('preview and copy a weight edit from the keyboard', async ({
  page,
  context,
}, testInfo) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');
  const example = page.getByRole('figure', { name: /first 16 weights/ });
  const scale = example.getByRole('slider', { name: 'Weight scale' });
  const result = example.getByRole('status', { name: 'Sample weight' });
  await expect(result).toHaveText('0.320 × 0.95 = 0.304');
  await expect(scale).toHaveValue('0.95');
  await page.screenshot({ path: testInfo.outputPath('landing-dark.png') });

  await scale.press('ArrowRight');
  await expect(scale).toBeFocused();
  await expect(result).toHaveText('0.320 × 1.00 = 0.320');
  await scale.press('Home');
  await expect(result).toHaveText('0.320 × 0.50 = 0.160');
  await scale.press('End');
  await expect(result).toHaveText('0.320 × 1.50 = 0.480');
  await example.getByRole('button', { name: 'Copy code', exact: true }).click();
  await expect
    .poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toBe(
      'def edit(model):\n    key = "model.norm.weight"\n    norm = model.weights[key]\n    norm[:16].mul_(1.50)',
    );
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await expect(scale).toHaveValue('1.5');
  await page.screenshot({ path: testInfo.outputPath('landing-light.png') });
});

test('reach the prompt copy button from the mobile hero', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ width: 320, height: 720 });
  await page.goto('/');
  await page.evaluate(() => document.fonts.ready);
  const example = page.getByRole('figure');
  const code = example.locator('pre');
  expect(await code.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  const lines = await code.locator('code').evaluate((element) => {
    const lineHeight = parseFloat(getComputedStyle(element).lineHeight);
    return Math.round(element.getBoundingClientRect().height / lineHeight);
  });
  expect(lines).toBe(4);
  await page.screenshot({ path: testInfo.outputPath('landing-mobile.png') });
  const link = page.getByRole('link', { name: 'Agent prompt', exact: true });
  await link.focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL('/#use-with-a-coding-agent');
  const section = page.getByRole('region', { name: 'Use a coding agent' });
  await expect(section.getByRole('heading')).toBeInViewport();
  await page.keyboard.press('Tab');
  await expect(
    section.getByRole('button', { name: 'Copy code' }),
  ).toBeFocused();
  expect(
    await section
      .locator('pre')
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBe(true);
});

test('adjust the sample weight by touch', async ({ browser }) => {
  const page = await browser.newPage({
    viewport: { width: 390, height: 844 },
    hasTouch: true,
    reducedMotion: 'reduce',
  });
  await page.goto('http://127.0.0.1:4322/');
  const tile = page.locator('#weight-tile');
  const before = await tile.boundingBox();
  const track = page.locator('ui-slider-track');
  const bounds = await track.boundingBox();
  await track.tap({ position: { x: bounds!.width * 0.75, y: 2 } });
  await expect(page.getByRole('slider', { name: 'Weight scale' })).toHaveValue(
    '1.25',
  );
  await expect(page.getByRole('figure').locator('code')).toContainText(
    'mul_(1.25)',
  );
  await expect(page.getByRole('status', { name: 'Sample weight' })).toHaveText(
    '0.320 × 1.25 = 0.400',
  );
  expect((await tile.boundingBox())!.y).toBeLessThan(before!.y);
  await page.close();
});

test('the edit and sample calculation remain readable without JavaScript', async ({
  browser,
}) => {
  const page = await browser.newPage({
    javaScriptEnabled: false,
    viewport: { width: 375, height: 812 },
  });
  await page.goto('http://127.0.0.1:4322/');
  const example = page.getByRole('figure');
  await expect(example.locator('pre')).toContainText('norm[:16].mul_(0.95)');
  await expect(example.locator('output')).toHaveText('0.320 × 0.95 = 0.304');
  await expect(example.getByText('Scale', { exact: true })).toBeHidden();
  await expect(
    page.getByRole('link', { name: 'Run your first edit' }),
  ).toHaveAttribute('href', '/docs/quickstart/');
  await page.close();
});

test('defer the texture on phones and when motion is reduced', async ({
  page,
}) => {
  const fetched = new Set<string>();
  page.on('request', (request) => fetched.add(new URL(request.url()).pathname));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const texture = page.locator('.weight-stack astro-island');
  const renderer = await texture.getAttribute('renderer-url');
  expect(renderer).toBeTruthy();
  expect(fetched.has(renderer!)).toBe(false);

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole('slider', { name: 'Weight scale' }).press('Home');
  await expect(page.getByRole('status', { name: 'Sample weight' })).toHaveText(
    '0.320 × 0.50 = 0.160',
  );
  expect(fetched.has(renderer!)).toBe(false);

  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await expect(texture).not.toHaveAttribute('ssr', '');
  expect(fetched.has(renderer!)).toBe(true);
  await expect(page.getByRole('slider', { name: 'Weight scale' })).toHaveValue(
    '0.5',
  );
});

test('follow the recorded Inkling reply to the guide and model', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('link', { name: /six rows of weights/ }).click();
  await expect(page).toHaveURL('/#inkling');
  const demo = page.getByRole('region', { name: 'Inkling Small in Javanese' });
  await expect(demo.getByRole('heading')).toBeInViewport();
  await expect(demo).toContainText('“Simbah, aku wis mangan.”');
  await expect(demo.getByText('“Mbah, kulo sampun nedha.”')).toHaveCount(2);
  await expect(demo).toContainText('repeated until the 96-token limit');
  await expect(demo).toContainText('stopped at token 13');
  const essay = demo.getByRole('link', { name: 'I tried to teach an AI when to be polite' });
  await expect(essay).toHaveAttribute(
    'href',
    'https://ta-0.com/blog/making-inkling-sound-javanese',
  );
  await expect(demo.getByRole('link', { name: 'experiment traces' })).toHaveAttribute(
    'href',
    '/docs/experiments/',
  );
  await expect(demo).toContainText('“Mbah, kulo sampun nedha.”');
  await expect(demo.getByRole('link', { name: 'Model on Hugging Face' })).toHaveAttribute(
    'href',
    'https://huggingface.co/thoristhor/inkling-small-javanese-wsm',
  );
  await demo.getByRole('link', { name: 'Reproduce the reply' }).click();
  await expect(page).toHaveURL('/docs/inkling/');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Inkling Small sessions');
});
