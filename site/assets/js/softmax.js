// A worked example, independent of the benchmark's Gaussian softmax experiment.
{
  const demo = document.getElementById("softmax-demo");
  const slider = demo.querySelector("input");
  const scores = Array.from(demo.querySelectorAll("thead th:not(:first-child)"), cell => Number(cell.textContent));
  const rows = demo.querySelectorAll("tbody tr");

  function shares(row, values) {
    const total = values.reduce((sum, v) => sum + v, 0);
    values.forEach((value, i) => {
      const cell = row.cells[i + 1] || row.insertCell();
      const share = value / total;
      cell.textContent = share.toFixed(4);
      cell.style.setProperty("--share", (100 * share) + "%");
    });
  }

  function update() {
    const temperature = slider.valueAsNumber;
    demo.querySelector("output").textContent = temperature.toFixed(2);
    const max = Math.max(...scores);
    shares(rows[1], scores.map(t => Math.exp((t - max) / temperature)));
  }

  shares(rows[0], scores);
  slider.addEventListener("input", update);
  update();
  demo.hidden = false;
}
