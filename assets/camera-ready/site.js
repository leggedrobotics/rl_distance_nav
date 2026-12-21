// Recalculate carousel sizes when an expandable gallery becomes visible.
document.querySelectorAll('details.supplementary-gallery').forEach((gallery) => {
 gallery.addEventListener('toggle', () => {
  if (gallery.open) requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
 });
});
