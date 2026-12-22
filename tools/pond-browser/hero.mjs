// Shared by the isolated benchmark and the staged Windows download page.
export function withSwimmer(html, prefix) {
  return html
    .replace('assets/pond.png', prefix+'still.webp')
    .replace('width="1060" height="900" alt="A mint-green tadpole swimming among gold pellets in Feed mode."',
      'width="1280" height="960" alt="Full pond with the swimmer marked by a gold ring."')
    .replace('Swim &amp; Feed · Captured in the Windows app</span>',
      'Full pond · Godot still</span><p class="watch-guide">The gold ring marks the tadpole in this still from Godot. In the app, zoom in to see its tail bend with each stroke.</p>')
    .replace('</head>', '  <link rel="stylesheet" href="'+prefix+'preview.css">\n  <script type="module" src="'+prefix+'preview.js"></script>\n</head>');
}
