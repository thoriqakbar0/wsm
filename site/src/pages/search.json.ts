import { getCollection } from 'astro:content';
import type { APIRoute } from 'astro';

export const GET: APIRoute = async () => {
  const docs = await getCollection('docs');
  const entries = docs.map((entry) => ({
    title: entry.body?.match(/^# (.+)$/m)?.[1] || entry.id,
    href: `/docs/${entry.id}/`,
    text: (entry.body || '')
      .replace(/[#*`\[\]()>|]/g, '')
      .replace(/\s+/g, ' ')
      .trim(),
  }));
  entries.unshift(
    {
      title: 'Introduction to Weight Space Mods',
      href: '/',
      text:
        'You fixed one reply. What else changed? Replay prompts and compare replies. ' +
        'Inkling Small Javanese checkpoint, reversible edits, wsm open and model.prefer. ' +
        'I tried to teach an AI when to be polite, Krama, R8 and the end token. ' +
        'Edit model weights with a coding agent. Preview a tensor edit with the weight scale ' +
        'slider, copy a Python example or use the agent prompt. WeightModel and execute_program ' +
        'provide weight access, baseline and candidate scores, and saved checkpoints. Experimental Tinker ' +
        'SDK integration through Modal Spindle trains a separate editing student from ' +
        'Codex teacher actions. Hosted Tinker training has not been verified. Research ' +
        'context includes LoRA, ROME, and task arithmetic.',
    },
    {
      title: 'Quickstart: edit weights with Python',
      href: '/docs/quickstart/',
      text:
        'Use uv to install the editing dependencies. Use the Python SDK to edit, ' +
        'evaluate, and save a local model. Run a trusted edit with wsm execute.',
    },
  );
  return new Response(JSON.stringify(entries), {
    headers: { 'Content-Type': 'application/json' },
  });
};
