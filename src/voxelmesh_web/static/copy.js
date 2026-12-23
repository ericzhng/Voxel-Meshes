// Copy the text of the element named by a button's "vm-copy-<id>" class.
document.addEventListener("click", (event) => {
  const button = event.target.closest && event.target.closest("[class*='vm-copy-']");
  if (!button) return;
  const id = [...button.classList].find((c) => c.startsWith("vm-copy-")).slice("vm-copy-".length);
  const source = document.getElementById(id);
  if (!source) return;
  const text = source.textContent;
  // The clipboard API needs HTTPS or localhost; elsewhere a hidden text box does it.
  const fallback = () => {
    const box = document.createElement("textarea");
    box.value = text;
    document.body.appendChild(box);
    box.select();
    document.execCommand("copy");
    box.remove();
  };
  if (navigator.clipboard) navigator.clipboard.writeText(text).catch(fallback);
  else fallback();
});
