// Not currently in use. There is no PostCSS config and no Tailwind
// directives in the stylesheets, so nothing here has any effect today;
// the interface is styled by src/styles/call.css.
//
// This file previously contained the shell command that was meant to
// create it, so it was not valid JavaScript either. Kept as a valid
// config so it is not mistaken for working setup.
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: { extend: {} },
  plugins: [],
};
