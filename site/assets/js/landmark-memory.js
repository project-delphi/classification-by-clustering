// Count only the two named dense float32 arrays, independently of solver and storage format.
{
  const demo = document.getElementById("memory-demo");
  const inputs = Array.from(demo.querySelectorAll("input"));
  const output = demo.querySelector("output");
  function size(entries) {
    const bytes = 4 * entries;
    if (bytes < 1024) return bytes + " bytes";
    const unit = bytes < 2 ** 20 ? 1 : bytes < 2 ** 30 ? 2 : 3;
    const amount = (bytes / 1024 ** unit).toLocaleString("en", { maximumFractionDigits: 2 });
    return amount + " " + ["bytes", "KiB", "MiB", "GiB"][unit];
  }

  function update() {
    const [n, m, r] = inputs.map(input => input.valueAsNumber);
    if (inputs.some(input => !input.validity.valid) || !Number.isSafeInteger(n * m) || !Number.isSafeInteger(m * r)) {
      output.textContent = "Enter positive whole numbers within the calculator’s range.";
      return;
    }
    output.textContent = `Training scores use ${size(n * m)}. Landmarks use ${size(m * r)}.`;
  }

  demo.addEventListener("input", update);
  update();
  demo.hidden = false;
}
