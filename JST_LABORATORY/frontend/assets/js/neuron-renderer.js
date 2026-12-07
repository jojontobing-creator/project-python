/* Interactive SVG Neural Network Topology Renderer */
const NeuronRenderer = {
  colors: {
    input: { fill: '#1d6ce0', stroke: '#1554b3', text: '#ffffff' },
    hidden: { fill: '#f59e0b', stroke: '#d97706', text: '#ffffff' },
    output: { fill: '#10b981', stroke: '#059669', text: '#ffffff' },
    selected: { fill: '#fb923c', stroke: '#ea580c', halo: 'rgba(249, 115, 22, 0.28)' },
  },

  render(container, graph, options = {}) {
    if (!container) return;
    if (!graph || !graph.layers || !graph.nodes || graph.nodes.length === 0) {
      container.innerHTML = '<div style="text-align:center;color:#94a3b8;padding:40px 10px;">Belum ada graf arsitektur.</div>';
      return;
    }

    const layers = graph.layers;
    const width = options.width || 430;
    const maxNeurons = Math.max(...layers.map((l) => Math.min(l.neurons, 8)), 2);
    const height = options.height || Math.max(240, maxNeurons * 48 + 70);
    const padX = 56;
    const padY = 44;
    const usableW = width - padX * 2;
    const usableH = height - padY - 26;
    const selectedId = options.selectedId || null;
    const showSideLabels = options.showSideLabels !== false;

    // Group visible nodes per layer (cap display at 8 per layer for clarity)
    const nodesByLayer = layers.map((l) =>
      graph.nodes.filter((n) => n.layer_index === l.index).slice(0, 8)
    );

    const posMap = {};
    nodesByLayer.forEach((layerNodes, lIdx) => {
      const x = layers.length > 1 ? padX + (lIdx / (layers.length - 1)) * usableW : width / 2;
      const cnt = layerNodes.length;
      const stepY = usableH / (cnt + 1);
      layerNodes.forEach((node, nIdx) => {
        posMap[node.id] = { x, y: padY + stepY * (nIdx + 1), node };
      });
    });

    let svg = `<svg class="neuron-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;

    // Layer titles
    if (options.showLayerTitles !== false) {
      layers.forEach((l, lIdx) => {
        const x = layers.length > 1 ? padX + (lIdx / (layers.length - 1)) * usableW : width / 2;
        svg += `<text x="${x}" y="16" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">${l.name}</text>`;
        svg += `<text x="${x}" y="30" text-anchor="middle" font-size="10" fill="#64748b">(${l.neurons} neuron)</text>`;
      });
    }

    // Draw edges
    const edges = graph.edges || [];
    edges.forEach((e) => {
      const s = posMap[e.source];
      const t = posMap[e.target];
      if (!s || !t) return;
      const isHighlighted = selectedId && (e.source === selectedId || e.target === selectedId);
      const w = Number(e.weight || 0);
      const stroke = isHighlighted ? '#f97316' : (w >= 0 ? '#94a3b8' : '#cbd5e1');
      const opacity = selectedId ? (isHighlighted ? 0.92 : 0.28) : 0.6;
      const sw = isHighlighted ? 2.1 : 1.1;
      svg += `<line x1="${s.x}" y1="${s.y}" x2="${t.x}" y2="${t.y}" stroke="${stroke}" stroke-opacity="${opacity}" stroke-width="${sw}" />`;
    });

    // Draw nodes
    const radius = options.nodeRadius || (maxNeurons > 5 ? 13 : 16);
    Object.values(posMap).forEach(({ x, y, node }) => {
      const isSel = selectedId === node.id;
      const c = this.colors[node.role] || this.colors.hidden;
      svg += `<g class="neuron-node" data-neuron-id="${node.id}">`;
      svg += `<title>${node.display_name || node.label}${node.bias !== null && node.bias !== undefined ? ' | Bias: ' + node.bias : ''}${node.activation !== null && node.activation !== undefined ? ' | Akt: ' + node.activation : ''}</title>`;
      if (isSel) {
        svg += `<circle cx="${x}" cy="${y}" r="${radius + 6}" fill="${this.colors.selected.halo}" />`;
      }
      svg += `<circle cx="${x}" cy="${y}" r="${radius}" fill="${isSel ? this.colors.selected.fill : c.fill}" stroke="${isSel ? this.colors.selected.stroke : c.stroke}" stroke-width="2" />`;
      svg += `<text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">${node.label}</text>`;

      if (showSideLabels) {
        if (node.role === 'input') {
          svg += `<text x="${x - radius - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" font-weight="600" fill="#334155">${node.label}</text>`;
        } else if (node.role === 'output') {
          svg += `<text x="${x + radius + 8}" y="${y + 4}" text-anchor="start" font-size="10.5" font-weight="600" fill="#334155">${node.label}</text>`;
        }
      }
      svg += `</g>`;
    });

    svg += `</svg>`;
    container.innerHTML = svg;

    // Bind click events for interactive neuron inspection
    if (typeof options.onSelect === 'function') {
      container.querySelectorAll('.neuron-node').forEach((g) => {
        g.addEventListener('click', () => {
          const nid = g.getAttribute('data-neuron-id');
          if (nid) options.onSelect(nid);
        });
      });
    }

    // Bias pills strip if container provided
    if (options.biasContainer) {
      const pills = layers
        .filter((l) => l.mean_bias !== null && l.mean_bias !== undefined)
        .map((l, idx) => `<span class="bias-pill">b${idx + 1} = ${Number(l.mean_bias).toFixed(2)}</span>`)
        .join('');
      options.biasContainer.innerHTML = pills;
    }
  },
};

window.NeuronRenderer = NeuronRenderer;
