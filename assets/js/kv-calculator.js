const calculator = document.querySelector('.kv-estimator');
const results = calculator.querySelector('[data-kv-results]');
const error = calculator.querySelector('[data-kv-error]');
const meter = calculator.querySelector('.kv-meter span');
const formatNumber = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 });

function formatBytes(bytes) {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
  let i = 0;
  while (bytes >= 1024 && i < units.length - 1) {
    bytes /= 1024;
    i++;
  }
  return `${formatNumber.format(bytes)} ${units[i]}`;
}

function showError(message) {
  results.hidden = true;
  error.textContent = message;
  error.hidden = false;
}

function updateCacheEstimate() {
  const values = {};
  for (const field of calculator.querySelectorAll('input, select')) {
    if (!field.validity.valid) {
      const label = field.labels[0].firstChild.textContent;
      const rule = field.name === 'budget' ? 'at least 0.001 GiB' : `a whole number of at least ${field.min}`;
      return showError(`${label}: enter ${rule}.`);
    }
    values[field.name] = Number(field.value);
  }
  const { tokens, sequences, budget, layers, heads, dimension, bytes, block, prefix } = values;
  if (prefix > tokens) return showError('Shared prefix tokens cannot exceed tokens per sequence.');

  const perToken = 2 * layers * heads * dimension * bytes;
  const blocksPerSequence = Math.ceil(tokens / block);
  const sharedBlocks = Math.floor(prefix / block);
  const blocks = sharedBlocks + sequences * (blocksPerSequence - sharedBlocks);
  const total = blocks * block * perToken;
  const capacity = budget * 1024 ** 3;
  if (!Number.isSafeInteger(sequences * blocksPerSequence * block * perToken) || capacity > Number.MAX_SAFE_INTEGER) {
    return showError('These inputs are too large for an accurate estimate. Reduce the workload or budget.');
  }
  const fraction = total / capacity;
  const savings = (sequences - 1) * sharedBlocks * block * perToken;
  const waste = (blocksPerSequence * block - tokens) * sequences * perToken;
  const balance = capacity - total;
  const status = balance === 0 ? 'exactly at budget' : `${formatBytes(Math.abs(balance))} ${balance < 0 ? 'over budget' : 'free'}`;
  const set = (name, text) => { results.querySelector(`[data-kv-${name}]`).textContent = text; };
  set('total', formatBytes(total));
  set('token', formatBytes(perToken));
  set('raw', formatBytes(tokens * sequences * perToken));
  set('savings', formatBytes(savings));
  set('waste', formatBytes(waste));
  set('balance', `${formatNumber.format(fraction * 100)}% of the KV budget, ${status}.`);
  const shared = sequences > 1 ? sharedBlocks * block : 0;
  set('note', `Physical blocks: ${formatNumber.format(blocks)}. Shared prefix tokens: ${formatNumber.format(shared)}.`);
  meter.style.width = `${Math.min(100, fraction * 100)}%`;
  meter.classList.toggle('over-budget', balance < 0);
  error.hidden = true;
  results.hidden = false;
}

calculator.addEventListener('input', updateCacheEstimate);
calculator.addEventListener('reset', () => requestAnimationFrame(updateCacheEstimate));
calculator.addEventListener('submit', event => event.preventDefault());
updateCacheEstimate();
calculator.hidden = false;
