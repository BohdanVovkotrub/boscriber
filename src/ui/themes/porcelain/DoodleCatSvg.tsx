import type { CatMoodId } from '../../catMood.js';

interface DoodleCatSvgProps {
  mood: CatMoodId;
  className?: string;
}

const INK = '#182028';
const FUR = '#D6DBE1';
const TEAL = '#0F6B73';
const TEAL_SOFT = '#D8ECEE';
const SAUSAGE = '#E39588';
const BOX = '#DFC498';
const BOX_DARK = '#C6A674';

/** Shared whiskers helper to keep the exact same doodle character face across scenes. */
function Whiskers({ cx, cy, spread = 26 }: { cx: number; cy: number; spread?: number }) {
  return (
    <g stroke={INK} strokeWidth="2.4" strokeLinecap="round">
      <line x1={cx - spread} y1={cy - 4} x2={cx - spread - 16} y2={cy - 7} />
      <line x1={cx - spread} y1={cy + 2} x2={cx - spread - 18} y2={cy + 2} />
      <line x1={cx - spread} y1={cy + 8} x2={cx - spread - 15} y2={cy + 11} />
      <line x1={cx + spread} y1={cy - 4} x2={cx + spread + 16} y2={cy - 7} />
      <line x1={cx + spread} y1={cy + 2} x2={cx + spread + 18} y2={cy + 2} />
      <line x1={cx + spread} y1={cy + 8} x2={cx + spread + 15} y2={cy + 11} />
    </g>
  );
}

/** Shared goofy close-set round eyes with configurable pupil offset & eyelid droop. */
function GoofyEyes({
  cx,
  cy,
  r = 12,
  px = 0,
  py = 0,
  lid = 0,
  className = '',
}: {
  cx: number;
  cy: number;
  r?: number;
  px?: number;
  py?: number;
  lid?: number;
  className?: string;
}) {
  const leftX = cx - r + 1;
  const rightX = cx + r - 1;
  return (
    <g className={className}>
      <circle cx={leftX} cy={cy} r={r} fill="#FFFFFF" stroke={INK} strokeWidth="3.2" />
      <circle cx={rightX} cy={cy} r={r} fill="#FFFFFF" stroke={INK} strokeWidth="3.2" />
      <circle cx={leftX + px} cy={cy + py} r="2.7" fill={INK} />
      <circle cx={rightX + px} cy={cy + py} r="2.7" fill={INK} />
      {lid > 0 && (
        <>
          <path
            d={`M ${leftX - r} ${cy - r + lid} Q ${leftX} ${cy - r + lid + 2} ${leftX + r} ${cy - r + lid} L ${leftX + r} ${cy - r - 2} L ${leftX - r} ${cy - r - 2} Z`}
            fill={FUR}
          />
          <path
            d={`M ${rightX - r} ${cy - r + lid} Q ${rightX} ${cy - r + lid + 2} ${rightX + r} ${cy - r + lid} L ${rightX + r} ${cy - r - 2} L ${rightX - r} ${cy - r - 2} Z`}
            fill={FUR}
          />
          <circle cx={leftX} cy={cy} r={r} fill="none" stroke={INK} strokeWidth="3.2" />
          <circle cx={rightX} cy={cy} r={r} fill="none" stroke={INK} strokeWidth="3.2" />
          <line x1={leftX - r + 1} y1={cy - r + lid} x2={leftX + r - 1} y2={cy - r + lid} stroke={INK} strokeWidth="3" strokeLinecap="round" />
          <line x1={rightX - r + 1} y1={cy - r + lid} x2={rightX + r - 1} y2={cy - r + lid} stroke={INK} strokeWidth="3" strokeLinecap="round" />
        </>
      )}
    </g>
  );
}

/** Shared triangular nose + ":3" cat mouth. */
function CatNoseMouth({ cx, cy, smile = true }: { cx: number; cy: number; smile?: boolean }) {
  return (
    <g>
      <path d={`M ${cx - 4.5} ${cy - 2} L ${cx + 4.5} ${cy - 2} L ${cx} ${cy + 3.5} Z`} fill={INK} />
      {smile ? (
        <path
          d={`M ${cx - 8} ${cy + 7} Q ${cx - 4} ${cy + 12} ${cx} ${cy + 7} Q ${cx + 4} ${cy + 12} ${cx + 8} ${cy + 7}`}
          fill="none"
          stroke={INK}
          strokeWidth="2.8"
          strokeLinecap="round"
        />
      ) : (
        <path
          d={`M ${cx - 7} ${cy + 10} Q ${cx} ${cy + 6} ${cx + 7} ${cy + 10}`}
          fill="none"
          stroke={INK}
          strokeWidth="2.8"
          strokeLinecap="round"
        />
      )}
    </g>
  );
}

/** Signature white-tipped flexible doodle tail. */
function WhiteTipTail({ d, tipPath, className = '' }: { d: string; tipPath: string; className?: string }) {
  return (
    <g className={className}>
      <path d={d} fill={FUR} stroke={INK} strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d={tipPath} fill="#FFFFFF" stroke={INK} strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
    </g>
  );
}

export function DoodleCatSvg({ mood, className = '' }: DoodleCatSvgProps) {
  return (
    <svg
      viewBox="0 0 200 180"
      className={`dc-svg ${className}`}
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      {mood === 'working' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 148 112 C 166 105, 168 62, 160 40 C 156 32, 146 34, 148 44 C 153 66, 152 94, 140 104 Z"
            tipPath="M 159 42 C 157 34, 147 35, 148 44 C 150 48, 157 47, 159 42 Z"
          />
          {/* Chubby bean body leaning forward */}
          <path
            d="M 55 96 C 48 68, 56 54, 62 42 L 73 56 C 84 52, 100 52, 111 56 L 122 42 C 128 54, 134 66, 134 74 C 154 76, 160 100, 152 122 C 144 138, 112 138, 86 135 C 62 132, 50 116, 55 96 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Tiny teal keyboard */}
          <polygon points="28,136 108,132 122,150 42,156" fill={TEAL} stroke={INK} strokeWidth="3.2" strokeLinejoin="round" />
          <line x1="42" y1="142" x2="104" y2="138" stroke={TEAL_SOFT} strokeWidth="2.2" strokeDasharray="6 4" />
          <line x1="48" y1="149" x2="110" y2="145" stroke={TEAL_SOFT} strokeWidth="2.2" strokeDasharray="6 4" />
          {/* Tapping stubby paws */}
          <path className="dc-tap-l" d="M 64 114 C 54 124, 52 135, 62 137 C 70 139, 75 131, 76 120" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path className="dc-tap-r" d="M 96 116 C 90 127, 92 138, 102 139 C 110 139, 112 130, 110 118" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <GoofyEyes cx={88} cy={84} r={13} px={-2} py={4} />
          <CatNoseMouth cx={88} cy={100} />
          <Whiskers cx={88} cy={97} spread={27} />
        </g>
      )}

      {mood === 'juggle' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 136 136 C 158 134, 166 106, 158 92 C 153 84, 144 88, 148 97 C 152 108, 148 124, 134 127 Z"
            tipPath="M 157 93 C 154 85, 145 88, 148 96 C 151 99, 156 97, 157 93 Z"
          />
          {/* Juggled teal balls arcing */}
          <circle className="dc-ball-1" cx="62" cy="40" r="8.5" fill={TEAL} stroke={INK} strokeWidth="3" />
          <circle className="dc-ball-2" cx="100" cy="22" r="8.5" fill="#FFFFFF" stroke={INK} strokeWidth="3" />
          <circle className="dc-ball-3" cx="138" cy="40" r="8.5" fill={TEAL} stroke={INK} strokeWidth="3" />
          {/* Sitting upright bean body */}
          <path
            d="M 64 146 C 56 122, 62 88, 66 72 L 64 52 L 80 65 C 92 61, 108 61, 120 65 L 136 52 L 134 72 C 138 88, 144 122, 136 146 C 122 154, 78 154, 64 146 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Tossing paws */}
          <path className="dc-tap-l" d="M 65 106 C 46 100, 42 86, 52 82 C 60 80, 66 88, 68 96" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path className="dc-tap-r" d="M 135 106 C 154 100, 158 86, 148 82 C 140 80, 134 88, 132 96" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          {/* Little feet */}
          <ellipse cx="78" cy="150" rx="11" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="122" cy="150" rx="11" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={88} r={12.5} px={0} py={-5} className="dc-eyes-track" />
          <CatNoseMouth cx={100} cy={104} />
          <Whiskers cx={100} cy={101} spread={26} />
        </g>
      )}

      {mood === 'fast' && (
        <g>
          {/* Speed lines */}
          <g className="dc-wind" stroke={TEAL} strokeWidth="3" strokeLinecap="round">
            <line x1="146" y1="62" x2="184" y2="62" />
            <line x1="156" y1="88" x2="190" y2="88" />
            <line x1="142" y1="116" x2="178" y2="116" />
          </g>
          <WhiteTipTail
            d="M 132 104 C 154 102, 174 96, 180 86 C 183 80, 175 76, 168 82 C 158 90, 144 94, 130 96 Z"
            tipPath="M 179 86 C 182 80, 174 77, 168 82 C 169 87, 174 89, 179 86 Z"
          />
          {/* Zooming chubby cat leaning forward */}
          <path
            d="M 44 92 C 42 68, 56 54, 72 52 L 84 40 L 90 54 C 102 52, 114 56, 122 64 L 136 54 L 132 72 C 144 88, 142 114, 124 124 C 100 136, 56 128, 44 92 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          <path d="M 52 110 C 34 112, 26 122, 34 128 C 42 132, 56 124, 62 118" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path d="M 74 122 C 62 134, 64 144, 74 144 C 82 144, 86 134, 86 126" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <GoofyEyes cx={74} cy={84} r={14} px={-4} py={0} />
          <circle cx="72" cy="106" r="5.5" fill={INK} />
          <Whiskers cx={76} cy={98} spread={25} />
        </g>
      )}

      {mood === 'waiting' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 134 142 C 158 144, 170 124, 162 110 C 157 102, 148 106, 152 115 C 156 124, 148 134, 134 134 Z"
            tipPath="M 161 111 C 157 103, 149 107, 152 115 C 155 117, 160 115, 161 111 Z"
          />
          <path
            d="M 64 148 C 56 120, 62 84, 66 66 L 64 46 L 82 60 C 94 56, 108 56, 120 60 L 136 46 L 134 66 C 138 84, 144 120, 136 148 C 120 156, 80 156, 64 148 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Paw propping up chin */}
          <path d="M 64 122 C 52 116, 54 102, 68 100 C 78 98, 84 106, 80 114" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path d="M 118 118 C 122 128, 114 138, 104 134" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <ellipse cx="80" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="120" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={84} r={12.5} px={5} py={0} lid={9} className="dc-eyes-side" />
          <CatNoseMouth cx={100} cy={100} smile={false} />
          <Whiskers cx={100} cy={97} spread={27} />
        </g>
      )}

      {mood === 'stretch' && (
        <g className="dc-stretch-body">
          <WhiteTipTail
            className="dc-tail"
            d="M 150 76 C 160 54, 158 34, 148 30 C 140 28, 138 38, 144 46 C 148 56, 146 68, 142 76 Z"
            tipPath="M 150 32 C 143 28, 139 36, 143 44 C 147 45, 152 40, 150 32 Z"
          />
          {/* Big curved cat stretch: paws low front, plump rear high */}
          <path
            d="M 26 138 C 24 130, 40 124, 56 124 C 60 104, 68 92, 74 82 L 82 68 L 90 80 C 102 74, 128 66, 148 76 C 164 86, 166 114, 158 140 C 154 148, 142 148, 140 138 C 138 124, 132 116, 122 116 C 102 116, 86 132, 62 138 C 46 142, 28 144, 26 138 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Blissfully squinted happy eyes */}
          <path d="M 60 108 Q 67 101 74 108" stroke={INK} strokeWidth="3.2" strokeLinecap="round" />
          <path d="M 80 108 Q 87 101 94 108" stroke={INK} strokeWidth="3.2" strokeLinecap="round" />
          <CatNoseMouth cx={76} cy={116} />
          <Whiskers cx={76} cy={114} spread={22} />
        </g>
      )}

      {mood === 'pacing' && (
        <g>
          {/* Dotted oval pacing path on floor */}
          <ellipse cx="100" cy="144" rx="58" ry="12" fill="none" stroke={TEAL} strokeWidth="2.4" strokeDasharray="6 6" opacity="0.7" />
          <g className="dc-pace-cat">
            <WhiteTipTail
              d="M 134 100 C 150 92, 156 70, 148 60 C 143 55, 136 60, 140 68 C 144 76, 140 88, 128 94 Z"
              tipPath="M 148 61 C 143 56, 137 60, 140 68 C 144 69, 148 66, 148 61 Z"
            />
            <path
              d="M 56 104 C 52 84, 58 70, 64 56 L 76 68 C 88 64, 102 64, 114 68 L 124 56 L 128 74 C 140 82, 142 108, 132 122 C 118 132, 70 132, 56 104 Z"
              fill={FUR}
              stroke={INK}
              strokeWidth="3.6"
              strokeLinejoin="round"
            />
            <path className="dc-step-l" d="M 70 124 L 66 142" stroke={INK} strokeWidth="5" strokeLinecap="round" />
            <path className="dc-step-r" d="M 92 126 L 96 144" stroke={INK} strokeWidth="5" strokeLinecap="round" />
            <path className="dc-step-l" d="M 116 124 L 122 142" stroke={INK} strokeWidth="5" strokeLinecap="round" />
            <GoofyEyes cx={86} cy={90} r={11.5} px={-4} py={3} />
            <CatNoseMouth cx={86} cy={106} smile={false} />
            <Whiskers cx={86} cy={102} spread={23} />
          </g>
        </g>
      )}

      {mood === 'scratch' && (
        <g>
          <WhiteTipTail
            d="M 136 142 C 158 140, 166 118, 158 106 C 153 100, 146 104, 149 112 C 152 120, 146 132, 134 134 Z"
            tipPath="M 157 107 C 153 101, 147 105, 149 112 C 152 114, 156 112, 157 107 Z"
          />
          <path
            d="M 62 146 C 54 118, 60 82, 68 66 L 68 46 L 84 60 C 96 56, 110 56, 122 62 L 138 50 L 134 70 C 142 90, 144 122, 134 146 C 118 154, 78 154, 62 146 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Back leg scratching furiously behind ear */}
          <path
            className="dc-scratch-leg"
            d="M 64 138 C 36 130, 34 94, 58 76 C 64 72, 72 78, 66 86 C 54 98, 52 118, 68 126"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          {/* Scratch motion ticks */}
          <g className="dc-scratch-leg" stroke={TEAL} strokeWidth="2.4" strokeLinecap="round">
            <line x1="46" y1="64" x2="54" y2="70" />
            <line x1="40" y1="76" x2="49" y2="78" />
          </g>
          {/* Goofy blissful face */}
          <path d="M 80 86 Q 88 78 96 86" stroke={INK} strokeWidth="3.2" strokeLinecap="round" />
          <path d="M 104 88 Q 112 80 120 88" stroke={INK} strokeWidth="3.2" strokeLinecap="round" />
          <CatNoseMouth cx={102} cy={100} />
          <path d="M 104 109 Q 108 117 112 109" fill="#E68A8A" stroke={INK} strokeWidth="2.2" />
          <Whiskers cx={102} cy={98} spread={25} />
        </g>
      )}

      {mood === 'coffee' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 136 142 C 160 140, 168 112, 160 98 C 154 90, 146 94, 150 104 C 154 114, 148 132, 134 134 Z"
            tipPath="M 159 99 C 155 91, 147 95, 150 104 C 154 105, 158 103, 159 99 Z"
          />
          <path
            d="M 64 148 C 56 120, 62 84, 66 66 L 64 46 L 82 60 C 94 56, 108 56, 120 60 L 136 46 L 134 66 C 138 84, 144 120, 136 148 C 120 156, 80 156, 64 148 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Teal coffee mug + animated steam */}
          <g>
            <path className="dc-steam-1" d="M 46 98 C 42 90, 50 84, 46 76" stroke={TEAL} strokeWidth="2.6" strokeLinecap="round" />
            <path className="dc-steam-2" d="M 56 96 C 52 88, 60 82, 56 74" stroke={TEAL} strokeWidth="2.6" strokeLinecap="round" />
            <rect x="34" y="106" width="32" height="30" rx="5" fill={TEAL} stroke={INK} strokeWidth="3.2" />
            <path d="M 66 113 C 76 113, 76 128, 66 128" fill="none" stroke={INK} strokeWidth="3.2" />
          </g>
          {/* Paw holding mug */}
          <path d="M 76 118 C 68 118, 62 122, 66 128 C 70 132, 78 130, 82 126" fill={FUR} stroke={INK} strokeWidth="3.2" strokeLinecap="round" />
          <ellipse cx="80" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="120" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={84} r={13} px={-4} py={2} lid={11} />
          <CatNoseMouth cx={100} cy={101} smile={false} />
          <Whiskers cx={100} cy={98} spread={27} />
        </g>
      )}

      {mood === 'sausage' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 136 142 C 160 140, 168 112, 160 98 C 154 90, 146 94, 150 104 C 154 114, 148 132, 134 134 Z"
            tipPath="M 159 99 C 155 91, 147 95, 150 104 C 154 105, 158 103, 159 99 Z"
          />
          <path
            d="M 62 148 C 54 120, 60 84, 66 66 L 64 46 L 82 60 C 94 56, 108 56, 120 60 L 136 46 L 134 66 C 140 84, 144 120, 136 148 C 120 156, 80 156, 62 148 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          <ellipse cx="80" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="120" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          {/* Chain of sausages dangling from mouth! */}
          <g className="dc-sausage-swing">
            <ellipse cx="78" cy="108" rx="13" ry="6.5" transform="rotate(-18 78 108)" fill={SAUSAGE} stroke={INK} strokeWidth="3" />
            <ellipse cx="56" cy="122" rx="13" ry="6.5" transform="rotate(-38 56 122)" fill={SAUSAGE} stroke={INK} strokeWidth="3" />
            <ellipse cx="38" cy="140" rx="12" ry="6" transform="rotate(-24 38 140)" fill={SAUSAGE} stroke={INK} strokeWidth="3" />
            <ellipse cx="116" cy="108" rx="12" ry="6.5" transform="rotate(20 116 108)" fill={SAUSAGE} stroke={INK} strokeWidth="3" />
          </g>
          <GoofyEyes cx={100} cy={82} r={13.5} px={0} py={2} />
          <path d="M 95.5 96 L 104.5 96 L 100 101 Z" fill={INK} />
          <Whiskers cx={100} cy={96} spread={28} />
        </g>
      )}

      {mood === 'litter' && (
        <g>
          {/* Cat sitting politely inside a neat teal litter box with deadpan focused stare */}
          <WhiteTipTail
            d="M 142 118 C 160 110, 166 84, 158 72 C 153 66, 146 70, 149 78 C 152 88, 148 104, 138 110 Z"
            tipPath="M 157 73 C 153 67, 147 71, 149 78 C 153 79, 157 77, 157 73 Z"
          />
          <path
            d="M 66 124 C 62 98, 66 76, 68 64 L 62 48 L 82 58 C 94 54, 108 54, 120 58 L 138 48 L 134 64 C 138 78, 140 100, 136 124 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Subtle cute cloud puff */}
          <path className="dc-steam-1" d="M 152 54 C 148 48, 156 42, 162 46 C 168 42, 174 50, 168 56" stroke="#9AA5B1" strokeWidth="2.4" strokeLinecap="round" />
          {/* Clean teal tray */}
          <polygon points="44,116 156,116 146,154 54,154" fill={TEAL} stroke={INK} strokeWidth="3.5" strokeLinejoin="round" />
          <line x1="47" y1="126" x2="153" y2="126" stroke={TEAL_SOFT} strokeWidth="2.2" opacity="0.6" />
          {/* Front paws gripping the tray rim */}
          <ellipse cx="78" cy="116" rx="10" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="122" cy="116" rx="10" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          {/* Hilarious ultra-serious philosophical stare */}
          <GoofyEyes cx={100} cy={82} r={13} px={0} py={0} lid={5} />
          <path d="M 92 103 L 108 103" stroke={INK} strokeWidth="3" strokeLinecap="round" />
          <path d="M 95.5 94 L 104.5 94 L 100 99 Z" fill={INK} />
          <Whiskers cx={100} cy={95} spread={26} />
        </g>
      )}

      {mood === 'smoke' && (
        <g>
          <WhiteTipTail
            className="dc-tail"
            d="M 136 142 C 160 140, 168 112, 160 98 C 154 90, 146 94, 150 104 C 154 114, 148 132, 134 134 Z"
            tipPath="M 159 99 C 155 91, 147 95, 150 104 C 154 105, 158 103, 159 99 Z"
          />
          <path
            d="M 64 148 C 56 120, 62 84, 66 66 L 64 46 L 82 60 C 94 56, 108 56, 120 60 L 136 46 L 134 66 C 138 84, 144 120, 136 148 C 120 156, 80 156, 64 148 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Paw holding cigarette + rising curly cartoon smoke */}
          <path d="M 65 118 C 50 116, 46 106, 56 102 C 64 100, 72 106, 74 112" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <line x1="50" y1="104" x2="32" y2="98" stroke="#FFFFFF" strokeWidth="5" strokeLinecap="round" />
          <line x1="50" y1="104" x2="32" y2="98" stroke={INK} strokeWidth="2.4" strokeLinecap="round" />
          <circle cx="31" cy="98" r="2.6" fill="#D64545" />
          <path className="dc-smoke-1" d="M 30 92 C 22 80, 38 72, 30 58" stroke="#8C97A4" strokeWidth="2.5" strokeLinecap="round" />
          <circle className="dc-smoke-2" cx="34" cy="46" r="5" fill="none" stroke="#9AA5B1" strokeWidth="2.2" />
          <ellipse cx="80" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="120" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={84} r={12.5} px={-4} py={1} lid={11} />
          <CatNoseMouth cx={100} cy={100} smile={false} />
          <Whiskers cx={100} cy={97} spread={27} />
        </g>
      )}

      {mood === 'sad' && (
        <g>
          {/* Hunched sad little loaf with droopy ears & single cartoon teardrop */}
          <path
            d="M 56 146 C 48 118, 56 80, 70 68 L 54 62 L 74 58 C 88 52, 112 52, 126 58 L 146 62 L 130 68 C 144 80, 150 118, 142 146 C 122 154, 76 154, 56 146 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Tail wrapped sadly around front */}
          <path d="M 62 146 C 84 156, 122 156, 138 144 C 142 138, 134 134, 124 138 C 108 144, 82 144, 68 138" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <GoofyEyes cx={100} cy={88} r={13.5} px={0} py={4} />
          {/* Sad diagonal eyebrows */}
          <line x1="80" y1="74" x2="94" y2="68" stroke={INK} strokeWidth="3" strokeLinecap="round" />
          <line x1="120" y1="74" x2="106" y2="68" stroke={INK} strokeWidth="3" strokeLinecap="round" />
          {/* Animated teardrop */}
          <path className="dc-tear" d="M 84 104 C 80 112, 88 112, 84 104 Z" fill="#6BB8C2" stroke={TEAL} strokeWidth="1.8" />
          <CatNoseMouth cx={100} cy={104} smile={false} />
          <Whiskers cx={100} cy={102} spread={25} />
        </g>
      )}

      {mood === 'rug' && (
        <g>
          {/* Flat teal oval rug */}
          <ellipse cx="100" cy="134" rx="72" ry="22" fill={TEAL} stroke={INK} strokeWidth="3.4" />
          <ellipse cx="100" cy="134" rx="58" ry="14" fill="none" stroke={TEAL_SOFT} strokeWidth="2" strokeDasharray="6 5" opacity="0.65" />
          <WhiteTipTail
            d="M 142 118 C 162 118, 174 102, 168 90 C 164 84, 156 88, 158 96 C 160 104, 152 110, 140 112 Z"
            tipPath="M 168 91 C 164 85, 157 88, 158 96 C 162 97, 166 95, 168 91 Z"
          />
          {/* Cat lounging belly-up on the rug */}
          <path
            d="M 46 114 C 40 94, 54 78, 70 80 L 66 64 L 84 74 C 102 72, 128 76, 144 92 C 154 104, 150 126, 134 134 C 110 144, 62 142, 46 114 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Four paws happily kicking in the air */}
          <path className="dc-kick-l" d="M 86 84 C 84 68, 94 64, 98 76" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path className="dc-kick-r" d="M 118 86 C 122 70, 132 70, 130 84" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path className="dc-kick-r" d="M 134 104 C 146 94, 154 102, 144 112" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <GoofyEyes cx={74} cy={104} r={11.5} px={2} py={-3} />
          <CatNoseMouth cx={74} cy={118} />
          <Whiskers cx={74} cy={115} spread={22} />
        </g>
      )}

      {mood === 'box' && (
        <g className="dc-box-wiggle">
          <WhiteTipTail
            className="dc-tail"
            d="M 142 126 C 166 124, 174 94, 164 78 C 158 70, 150 76, 154 86 C 158 98, 152 114, 140 118 Z"
            tipPath="M 164 79 C 159 71, 151 77, 154 86 C 158 87, 162 84, 164 79 Z"
          />
          {/* Squished cat head peeking out of cardboard box */}
          <path
            d="M 60 106 C 56 80, 62 66, 66 56 L 64 38 L 84 52 C 94 48, 106 48, 116 52 L 136 38 L 134 56 C 138 66, 144 80, 140 106 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Cardboard box */}
          <rect x="48" y="102" width="104" height="52" rx="4" fill={BOX} stroke={INK} strokeWidth="3.5" strokeLinejoin="round" />
          <polygon points="48,102 34,116 48,116" fill={BOX_DARK} stroke={INK} strokeWidth="3.2" strokeLinejoin="round" />
          <polygon points="152,102 166,116 152,116" fill={BOX_DARK} stroke={INK} strokeWidth="3.2" strokeLinejoin="round" />
          {/* Little paws resting on box rim */}
          <ellipse cx="76" cy="103" rx="10" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="124" cy="103" rx="10" ry="6" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={74} r={13} px={0} py={0} />
          <CatNoseMouth cx={100} cy={90} />
          <Whiskers cx={100} cy={87} spread={27} />
        </g>
      )}

      {mood === 'tired' && (
        <g>
          <WhiteTipTail
            d="M 150 128 C 168 130, 180 122, 182 114 C 183 108, 174 106, 168 112 C 162 118, 156 120, 148 120 Z"
            tipPath="M 181 114 C 182 108, 174 107, 168 112 C 170 117, 176 118, 181 114 Z"
          />
          {/* Melted pancake cat */}
          <path
            d="M 32 132 C 28 112, 46 96, 62 96 L 62 80 L 78 92 C 98 86, 132 90, 152 108 C 164 118, 162 138, 146 142 C 114 146, 56 146, 32 132 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Reassuring little thumbs-up paw */}
          <g className="dc-thumb">
            <path d="M 102 116 C 102 104, 108 92, 114 94 C 118 96, 116 106, 114 110 C 122 110, 124 122, 114 126 C 106 128, 102 122, 102 116 Z" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinejoin="round" />
          </g>
          <GoofyEyes cx={72} cy={114} r={11.5} px={0} py={2} lid={11} />
          <CatNoseMouth cx={72} cy={128} />
          <Whiskers cx={72} cy={126} spread={23} />
        </g>
      )}

      {mood === 'almost' && (
        <g>
          <WhiteTipTail
            className="dc-tail-fast"
            d="M 140 120 C 164 114, 172 80, 164 62 C 159 54, 150 58, 154 68 C 158 84, 152 106, 138 112 Z"
            tipPath="M 163 63 C 159 55, 151 59, 154 68 C 158 69, 162 67, 163 63 Z"
          />
          <path
            d="M 52 126 C 48 98, 56 76, 66 64 L 66 42 L 84 58 C 96 54, 110 54, 122 60 L 136 44 L 134 68 C 146 84, 148 114, 136 134 C 118 144, 68 142, 52 126 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          <ellipse cx="72" cy="138" rx="12" ry="6.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse cx="116" cy="138" rx="12" ry="6.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={94} cy={86} r={14} px={-3} py={-1} />
          <CatNoseMouth cx={94} cy={104} />
          <Whiskers cx={94} cy={100} spread={27} />
        </g>
      )}

      {mood === 'excited' && (
        <g>
          {/* Sparkling teal stars */}
          <path className="dc-star-1" d="M 38 46 L 42 54 L 50 58 L 42 62 L 38 70 L 34 62 L 26 58 L 34 54 Z" fill={TEAL} />
          <path className="dc-star-2" d="M 162 36 L 165 43 L 172 46 L 165 49 L 162 56 L 159 49 L 152 46 L 159 43 Z" fill={TEAL} />
          <path className="dc-star-3" d="M 168 104 L 171 109 L 176 112 L 171 115 L 168 120 L 165 115 L 160 112 L 165 109 Z" fill="#E39588" />
          <WhiteTipTail
            d="M 134 118 C 156 116, 166 90, 158 76 C 153 70, 146 74, 149 82 C 152 92, 146 108, 132 110 Z"
            tipPath="M 157 77 C 153 71, 147 75, 149 82 C 153 83, 157 81, 157 77 Z"
          />
          {/* Leaping joyfully mid-air */}
          <path
            d="M 66 130 C 58 104, 62 76, 68 62 L 66 42 L 84 56 C 94 52, 106 52, 116 56 L 134 42 L 132 62 C 138 76, 142 104, 134 130 C 120 138, 80 138, 66 130 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Raised cheering paws */}
          <path d="M 64 90 C 44 76, 36 62, 46 56 C 54 52, 64 64, 68 76" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path d="M 136 90 C 156 76, 164 62, 154 56 C 146 52, 136 64, 132 76" fill={FUR} stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          {/* Jumping feet */}
          <path d="M 76 132 C 66 146, 58 150, 66 154 C 74 156, 84 146, 88 136" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path d="M 124 132 C 134 146, 142 150, 134 154 C 126 156, 116 146, 112 136" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <GoofyEyes cx={100} cy={80} r={13.5} px={0} py={-1} />
          <path d="M 90 98 Q 100 112 110 98 Z" fill="#E68A8A" stroke={INK} strokeWidth="2.8" strokeLinejoin="round" />
          <Whiskers cx={100} cy={94} spread={27} />
        </g>
      )}

      {mood === 'error-shock' && (
        <g>
          {/* Puffed bottle-brush tail */}
          <path
            d="M 140 94 L 154 84 L 148 76 L 164 64 L 154 58 L 168 42 L 154 38 L 158 24 L 144 36 L 138 28 L 134 48 L 128 46 L 134 68 L 128 74 L 136 92 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.2"
            strokeLinejoin="round"
          />
          {/* High arched bristled back */}
          <path
            d="M 48 142 L 54 108 C 46 96, 48 80, 56 72 L 50 56 L 68 64 C 80 58, 92 60, 98 66 L 106 54 L 116 64 L 126 56 L 134 68 L 144 66 L 146 86 L 152 142 L 136 142 L 132 110 C 118 98, 92 100, 78 114 L 68 142 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.5"
            strokeLinejoin="round"
          />
          <GoofyEyes cx={76} cy={86} r={14} px={0} py={0} />
          <circle cx="76" cy="107" r="5.5" fill="#E68A8A" stroke={INK} strokeWidth="2.8" />
          <Whiskers cx={76} cy={100} spread={25} />
        </g>
      )}

      {mood === 'annoyed' && (
        <g>
          {/* Fast impatient flicking tail */}
          <WhiteTipTail
            className="dc-tail-fast"
            d="M 136 138 C 164 132, 174 96, 162 78 C 156 70, 147 75, 152 85 C 158 98, 152 122, 134 128 Z"
            tipPath="M 161 79 C 156 71, 148 75, 152 84 C 156 87, 160 84, 161 79 Z"
          />
          {/* Comic irritation mark above ear */}
          <g stroke="#C83434" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M 140 42 L 146 48 L 140 54" />
            <path d="M 156 42 L 150 48 L 156 54" />
          </g>
          {/* Grumpy upright bean cat */}
          <path
            d="M 64 148 C 56 122, 60 86, 66 68 L 62 48 L 82 61 C 94 57, 108 57, 120 61 L 138 48 L 134 68 C 140 86, 144 122, 136 148 C 120 156, 80 156, 64 148 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.6"
            strokeLinejoin="round"
          />
          {/* Crossed grumpy arms */}
          <path d="M 64 114 C 78 122, 104 122, 118 112" fill="none" stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          <path d="M 136 114 C 122 124, 96 126, 80 118" fill="none" stroke={INK} strokeWidth="3.4" strokeLinecap="round" />
          {/* Impatiently tapping foot */}
          <ellipse cx="80" cy="152" rx="11" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <ellipse className="dc-tap-r" cx="122" cy="150" rx="11.5" ry="5.5" fill={FUR} stroke={INK} strokeWidth="3.2" />
          <GoofyEyes cx={100} cy={86} r={12} px={0} py={2} lid={7} />
          {/* Sharp furrowed V-eyebrows */}
          <line x1="74" y1="68" x2="96" y2="78" stroke={INK} strokeWidth="3.6" strokeLinecap="round" />
          <line x1="126" y1="68" x2="104" y2="78" stroke={INK} strokeWidth="3.6" strokeLinecap="round" />
          <CatNoseMouth cx={100} cy={101} smile={false} />
          <Whiskers cx={100} cy={98} spread={27} />
        </g>
      )}

      {mood === 'error-panic' && (
        <g>
          {/* Flying comic sweat drops */}
          <g className="dc-sweat" fill="#6BB8C2" stroke={INK} strokeWidth="2.2">
            <path d="M 38 48 C 28 42, 26 52, 38 48 Z" />
            <path d="M 162 46 C 172 40, 174 50, 162 46 Z" />
            <path d="M 168 70 C 178 68, 176 78, 168 70 Z" />
          </g>
          {/* Spiky panicked cat leaping with all four paws splayed */}
          <path
            d="M 66 130 L 56 122 L 64 110 L 54 98 L 64 88 L 62 66 L 58 44 L 78 58 L 92 50 L 100 56 L 108 50 L 122 58 L 142 44 L 138 66 L 136 88 L 146 98 L 136 110 L 144 122 L 134 130 C 118 138, 82 138, 66 130 Z"
            fill={FUR}
            stroke={INK}
            strokeWidth="3.5"
            strokeLinejoin="round"
          />
          {/* Splayed front & hind paws */}
          <path d="M 62 96 C 42 86, 30 80, 34 72 C 40 66, 52 76, 62 84" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path d="M 138 96 C 158 86, 170 80, 166 72 C 160 66, 148 76, 138 84" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path d="M 74 132 C 62 146, 52 152, 60 156 C 68 158, 80 146, 86 136" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <path d="M 126 132 C 138 146, 148 152, 140 156 C 132 158, 120 146, 114 136" fill={FUR} stroke={INK} strokeWidth="3.3" strokeLinecap="round" />
          <GoofyEyes cx={100} cy={78} r={14.5} px={0} py={0} />
          {/* Wide yelling comic mouth */}
          <path d="M 86 98 C 90 120, 110 120, 114 98 Z" fill="#5A1F1F" stroke={INK} strokeWidth="3" strokeLinejoin="round" />
          <path d="M 92 112 Q 100 106 108 112" fill="#E68A8A" stroke={INK} strokeWidth="2" />
          <Whiskers cx={100} cy={95} spread={28} />
        </g>
      )}
    </svg>
  );
}
