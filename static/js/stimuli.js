/**
 * Crisp SVG stimulus renderers for:
 * - Peripheral animal-face targets (Tasks 1 & 2, Yoo et al. 2024)
 * - Rapid Naming geometric shapes (Task 6, Azevedo et al. 2026)
 */

export function renderAnimalFaceSvg(animal) {
  const map = {
    bear: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <circle cx="28" cy="30" r="18" fill="#8B5A2B" stroke="#1E293B" stroke-width="3"/>
        <circle cx="92" cy="30" r="18" fill="#8B5A2B" stroke="#1E293B" stroke-width="3"/>
        <circle cx="28" cy="30" r="9" fill="#D2A679"/>
        <circle cx="92" cy="30" r="9" fill="#D2A679"/>
        <circle cx="60" cy="64" r="42" fill="#A06A3B" stroke="#1E293B" stroke-width="3.5"/>
        <ellipse cx="60" cy="76" rx="20" ry="15" fill="#E6C9A8"/>
        <circle cx="44" cy="56" r="6" fill="#0F172A"/>
        <circle cx="76" cy="56" r="6" fill="#0F172A"/>
        <circle cx="42" cy="54" r="2" fill="#FFFFFF"/>
        <circle cx="74" cy="54" r="2" fill="#FFFFFF"/>
        <ellipse cx="60" cy="70" rx="8" ry="6" fill="#0F172A"/>
        <path d="M52 82 Q60 88 68 82" fill="none" stroke="#0F172A" stroke-width="3" stroke-linecap="round"/>
      </svg>`,
    cat: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <polygon points="22,52 26,14 54,34" fill="#F59E0B" stroke="#1E293B" stroke-width="3"/>
        <polygon points="98,52 94,14 66,34" fill="#F59E0B" stroke="#1E293B" stroke-width="3"/>
        <polygon points="28,44 30,24 46,35" fill="#FDE68A"/>
        <polygon points="92,44 90,24 74,35" fill="#FDE68A"/>
        <circle cx="60" cy="66" r="40" fill="#FBBF24" stroke="#1E293B" stroke-width="3.5"/>
        <circle cx="44" cy="58" r="6.5" fill="#0F172A"/>
        <circle cx="76" cy="58" r="6.5" fill="#0F172A"/>
        <polygon points="60,72 53,65 67,65" fill="#EC4899"/>
        <path d="M50 78 Q60 85 70 78" fill="none" stroke="#1E293B" stroke-width="3" stroke-linecap="round"/>
        <line x1="16" y1="68" x2="36" y2="70" stroke="#1E293B" stroke-width="2.5"/>
        <line x1="16" y1="78" x2="36" y2="76" stroke="#1E293B" stroke-width="2.5"/>
        <line x1="84" y1="70" x2="104" y2="68" stroke="#1E293B" stroke-width="2.5"/>
        <line x1="84" y1="76" x2="104" y2="78" stroke="#1E293B" stroke-width="2.5"/>
      </svg>`,
    dog: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <ellipse cx="22" cy="62" rx="14" ry="30" fill="#78350F" stroke="#1E293B" stroke-width="3"/>
        <ellipse cx="98" cy="62" rx="14" ry="30" fill="#78350F" stroke="#1E293B" stroke-width="3"/>
        <circle cx="60" cy="62" r="40" fill="#D97706" stroke="#1E293B" stroke-width="3.5"/>
        <ellipse cx="60" cy="76" rx="22" ry="17" fill="#FEF3C7"/>
        <circle cx="44" cy="54" r="6.5" fill="#0F172A"/>
        <circle cx="76" cy="54" r="6.5" fill="#0F172A"/>
        <ellipse cx="60" cy="69" rx="9" ry="6.5" fill="#0F172A"/>
        <ellipse cx="60" cy="87" rx="7" ry="9" fill="#F43F5E" stroke="#1E293B" stroke-width="2"/>
      </svg>`,
    fox: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <polygon points="22,52 24,12 54,36" fill="#EA580C" stroke="#1E293B" stroke-width="3"/>
        <polygon points="98,52 96,12 66,36" fill="#EA580C" stroke="#1E293B" stroke-width="3"/>
        <polygon points="60,104 18,58 60,26 102,58" fill="#F97316" stroke="#1E293B" stroke-width="3.5"/>
        <polygon points="60,104 28,68 60,74 92,68" fill="#F8FAFC"/>
        <circle cx="44" cy="58" r="6" fill="#0F172A"/>
        <circle cx="76" cy="58" r="6" fill="#0F172A"/>
        <circle cx="60" cy="94" r="7" fill="#0F172A"/>
      </svg>`,
    rabbit: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <ellipse cx="42" cy="28" rx="11" ry="26" fill="#E2E8F0" stroke="#1E293B" stroke-width="3"/>
        <ellipse cx="78" cy="28" rx="11" ry="26" fill="#E2E8F0" stroke="#1E293B" stroke-width="3"/>
        <ellipse cx="42" cy="28" rx="5.5" ry="18" fill="#FDA4AF"/>
        <ellipse cx="78" cy="28" rx="5.5" ry="18" fill="#FDA4AF"/>
        <circle cx="60" cy="72" r="36" fill="#F8FAFC" stroke="#1E293B" stroke-width="3.5"/>
        <circle cx="46" cy="66" r="5.5" fill="#0F172A"/>
        <circle cx="74" cy="66" r="5.5" fill="#0F172A"/>
        <polygon points="60,79 54,73 66,73" fill="#FB7185"/>
        <path d="M51 86 Q60 92 69 86" fill="none" stroke="#1E293B" stroke-width="2.5" stroke-linecap="round"/>
      </svg>`,
    panda: `
      <svg viewBox="0 0 120 120" width="112" height="112">
        <circle cx="28" cy="30" r="16" fill="#0F172A"/>
        <circle cx="92" cy="30" r="16" fill="#0F172A"/>
        <circle cx="60" cy="64" r="41" fill="#F8FAFC" stroke="#1E293B" stroke-width="3.5"/>
        <ellipse cx="43" cy="58" rx="13" ry="16" transform="rotate(-14 43 58)" fill="#0F172A"/>
        <ellipse cx="77" cy="58" rx="13" ry="16" transform="rotate(14 77 58)" fill="#0F172A"/>
        <circle cx="44" cy="56" r="4" fill="#FFFFFF"/>
        <circle cx="76" cy="56" r="4" fill="#FFFFFF"/>
        <ellipse cx="60" cy="73" rx="8" ry="5.5" fill="#0F172A"/>
        <path d="M52 83 Q60 89 68 83" fill="none" stroke="#0F172A" stroke-width="3" stroke-linecap="round"/>
      </svg>`,
  };
  return map[animal] || map.bear;
}

export function renderRapidNamingShapeSvg(shape, color) {
  const colorHexMap = {
    yellow: '#FACC15',
    green: '#22C55E',
    blue: '#2563EB',
  };
  const fill = colorHexMap[color] || '#2563EB';
  const stroke = '#0F172A';

  if (shape === 'circle') {
    return `<svg viewBox="0 0 80 80" width="58" height="58"><circle cx="40" cy="40" r="30" fill="${fill}" stroke="${stroke}" stroke-width="3.5"/></svg>`;
  }
  if (shape === 'square') {
    return `<svg viewBox="0 0 80 80" width="58" height="58"><rect x="12" y="12" width="56" height="56" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="3.5"/></svg>`;
  }
  // triangle
  return `<svg viewBox="0 0 80 80" width="58" height="58"><polygon points="40,10 70,68 10,68" fill="${fill}" stroke="${stroke}" stroke-width="3.5" stroke-linejoin="round"/></svg>`;
}

export const STROOP_COLOR_HEX = {
  red: '#DC2626',
  blue: '#2563EB',
  green: '#16A34A',
  yellow: '#EAB308',
};
