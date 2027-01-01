(function () {
  'use strict';

  // Highlight the table-of-contents entry of the section in view.
  const tocLinks = Array.from(document.querySelectorAll('.page-toc a'));
  const tocTargets = tocLinks.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  function updateToc() {
    const y = window.scrollY + window.innerHeight * 0.3;
    let current = null;
    tocTargets.forEach((el) => { if (el.getBoundingClientRect().top + window.scrollY <= y) current = el; });
    tocLinks.forEach((a) => a.classList.toggle('is-active', current && a.getAttribute('href') === '#' + current.id));
  }
  window.addEventListener('scroll', updateToc, { passive: true });
  updateToc();

  // Play muted videos only while they are on screen.
  const visibility = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      const v = e.target;
      if (e.isIntersecting) {
        if (v.preload === 'none') v.preload = 'auto';
        v.play().catch(() => {});
      } else {
        v.pause();
      }
    });
  }, { threshold: 0.35 });
  document.querySelectorAll('video[data-autoplay]').forEach((v) => visibility.observe(v));

  // Copy BibTeX.
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const text = document.querySelector(btn.dataset.copy).textContent;
      navigator.clipboard.writeText(text).then(() => {
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
      });
    });
  });
})();
