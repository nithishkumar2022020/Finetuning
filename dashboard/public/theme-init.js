// External pre-paint theme hydrator (preserves strict script-src 'self')
(function () {
  try {
    var saved = localStorage.getItem("toolforge-theme");
    var theme =
      saved === "light" || saved === "dark"
        ? saved
        : window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches
          ? "light"
          : "dark";
    document.documentElement.setAttribute("data-theme", theme);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", theme === "dark" ? "#0A0A0A" : "#F6F4EE");
    }
  } catch (_e) {}
})();
