/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        panel: 'rgb(22 27 34)',
        surface: 'rgb(30 37 48)',
        border: 'rgb(48 56 70)',
        accent: 'rgb(79 195 247)',
        accent2: 'rgb(156 39 176)',
        text: 'rgb(227 232 240)',
        subtext: 'rgb(140 150 170)',
      },
    },
  },
  plugins: [],
};
