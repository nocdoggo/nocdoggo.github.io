const markCurrentPage = () => {
  const path = location.pathname.replace(/^\/publication_types\//, '/publications/').replace(/^\/tags\//, '/courses/');
  for (const link of document.querySelectorAll('#nav-menu a')) {
    const current = link.hash
      ? path === '/' && link.hash === (location.hash || '#about')
      : path.startsWith(link.pathname);
    if (current) link.setAttribute('aria-current', link.hash ? 'location' : 'page');
    else link.removeAttribute('aria-current');
  }
};
markCurrentPage();
window.addEventListener('hashchange', markCurrentPage);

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
  const playback = controls.querySelector('.journey-playback');
  const [previous, next] = controls.querySelectorAll('button:not(.journey-playback)');
  const syncButtons = () => {
    const limit = journey.scrollWidth - journey.clientWidth;
    controls.hidden = limit <= 1;
    previous.disabled = journey.scrollLeft <= 1;
    next.disabled = journey.scrollLeft >= limit - 1;
  };
  const advance = direction => {
    const step = journey.firstElementChild.getBoundingClientRect().width;
    const index = (journey.scrollLeft + direction) / step;
    const target = direction > 0 ? Math.floor(index) + 1 : Math.ceil(index) - 1;
    journey.scrollTo({ left: target * step });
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

  if (playback) {
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const endPause = 3000;
    let playing = true;
    let inView = false;
    let hovering = false;
    let direction = 1;
    let frame;

    const syncPlayback = () => {
      cancelAnimationFrame(frame);
      playback.hidden = reducedMotion.matches;
      playback.classList.toggle('paused', !playing);
      playback.setAttribute('aria-label', playing ? 'Pause timeline' : 'Play timeline');
      if (!playing || reducedMotion.matches || !inView || hovering || document.hidden) return;

      const pixelsPerSecond = Math.min(42, journey.firstElementChild.offsetWidth / 8);
      let position = journey.scrollLeft;
      let last = performance.now();
      if (position <= 0 || position >= journey.scrollWidth - journey.clientWidth) {
        direction = position <= 0 ? 1 : -1;
        last += endPause;
      }
      const roll = now => {
        if (now > last) {
          const limit = journey.scrollWidth - journey.clientWidth;
          const distance = pixelsPerSecond * Math.min(now - last, 64) / 1000;
          position = Math.max(0, Math.min(limit, position + direction * distance));
          journey.scrollTo({ left: position, behavior: 'instant' });
          last = now;
          if (position === 0 || position === limit) {
            direction *= -1;
            last += endPause;
          }
        }
        frame = requestAnimationFrame(roll);
      };
      frame = requestAnimationFrame(roll);
    };

    const pause = () => {
      playing = false;
      syncPlayback();
    };
    playback.addEventListener('click', () => {
      playing = !playing;
      syncPlayback();
    });
    previous.addEventListener('click', pause);
    next.addEventListener('click', pause);
    journey.addEventListener('focusin', pause);
    journey.addEventListener('pointerdown', pause);
    journey.addEventListener('wheel', event => {
      if (event.deltaX || event.shiftKey) pause();
    }, { passive: true });
    journey.addEventListener('pointerenter', event => {
      hovering = event.pointerType === 'mouse';
      syncPlayback();
    });
    journey.addEventListener('pointerleave', () => {
      hovering = false;
      syncPlayback();
    });
    reducedMotion.addEventListener('change', syncPlayback);
    document.addEventListener('visibilitychange', syncPlayback);
    new IntersectionObserver(([entry]) => {
      inView = entry.intersectionRatio >= 0.35;
      syncPlayback();
    }, { threshold: 0.35 }).observe(journey);
  }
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
