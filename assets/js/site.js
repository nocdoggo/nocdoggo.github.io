document.querySelectorAll('[data-paper-browser]').forEach(browser => {
  const filters = browser.querySelector('.paper-filters');
  const cards = [...browser.querySelectorAll('[data-paper-topic]')];
  const count = browser.querySelector('.paper-count');
  filters.hidden = false;
  filters.querySelectorAll('button').forEach(button => {
    button.addEventListener('click', () => {
      filters.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      const topic = button.dataset.paperFilter;
      cards.forEach(card => { card.hidden = topic !== 'all' && card.dataset.paperTopic !== topic; });
      const visible = cards.filter(card => !card.hidden).length;
      count.textContent = `${visible} ${visible === 1 ? 'work' : 'works'}${topic === 'all' ? ' · all areas' : ` · ${button.textContent}`}`;
    });
  });
});

const journey = document.querySelector('.journey-track');
if (journey) {
  const controls = document.querySelector('.journey-controls');
  const [previous, next] = controls.querySelectorAll('button');
  const syncButtons = () => {
    const limit = journey.scrollWidth - journey.clientWidth;
    controls.hidden = limit <= 1;
    previous.disabled = journey.scrollLeft <= 1;
    next.disabled = journey.scrollLeft >= limit - 1;
  };
  const advance = direction => {
    const step = journey.children[1].offsetLeft - journey.children[0].offsetLeft;
    journey.scrollBy({ left: direction * step });
  };
  previous.addEventListener('click', () => advance(-1));
  next.addEventListener('click', () => advance(1));
  journey.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    advance(event.key === 'ArrowRight' ? 1 : -1);
  });
  journey.addEventListener('scroll', syncButtons, { passive: true });
  new ResizeObserver(syncButtons).observe(journey);
  syncButtons();
}

const readerTools = document.querySelector('.reader-tools');
if (readerTools) {
  readerTools.hidden = false;
  const status = readerTools.querySelector('[role="status"]');
  const message = readerTools.querySelector('.reader-message');
  const address = readerTools.querySelector('[data-share-url]');
  const copyButton = readerTools.querySelector('[data-copy-page]');
  let messageTimer;
  copyButton.addEventListener('click', async () => {
    clearTimeout(messageTimer);
    address.hidden = true;
    try {
      await navigator.clipboard.writeText(window.location.href);
      status.textContent = 'Page link copied';
      message.hidden = false;
      messageTimer = setTimeout(() => { message.hidden = true; }, 3000);
    } catch {
      status.textContent = 'Clipboard unavailable. Copy this address:';
      address.value = window.location.href;
      address.hidden = false;
      message.hidden = false;
      address.focus();
      address.select();
    }
  });
  address.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      message.hidden = true;
      copyButton.focus();
    }
  });
  readerTools.querySelector('[data-back-to-top]').addEventListener('click', () => {
    window.scrollTo({top: 0, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  });
  const progress = document.querySelector('.reading-progress');
  const article = document.querySelector('article');
  const updateProgress = () => {
    const headerHeight = document.querySelector('.page-header').getBoundingClientRect().height;
    const top = article.getBoundingClientRect().top + window.scrollY - headerHeight;
    const travel = article.offsetHeight - window.innerHeight + headerHeight;
    progress.value = travel > 0 ? Math.min(100, Math.max(0, (window.scrollY - top) / travel * 100)) : 100;
  };
  let framePending = false;
  window.addEventListener('scroll', () => {
    if (framePending) return;
    framePending = true;
    requestAnimationFrame(() => { updateProgress(); framePending = false; });
  }, {passive: true});
  window.addEventListener('resize', updateProgress);
  new ResizeObserver(updateProgress).observe(article);
  updateProgress();
}
