import React, { useEffect, useRef } from "react";
import gsap from "gsap";

interface ResearchBackdropProps {
  isActive: boolean;
}

export default function ResearchBackdrop({ isActive }: ResearchBackdropProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const clusterRef = useRef<HTMLDivElement | null>(null);
  const layerRefs = useRef<(HTMLDivElement | null)[]>([]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const ctx = gsap.context(() => {
      const items = layerRefs.current.filter(Boolean) as HTMLDivElement[];

      if (!prefersReduced) {
        // Staggered ambient floating motion (6s–11s organic yoyo drift)
        const floats = [
          { y: -14, rotateX: 9, rotateY: 16, rotateZ: -6, duration: 8.2 },
          { y: 12, rotateX: -7, rotateY: -15, rotateZ: 7, duration: 9.6 },
          { y: -10, rotateX: 6, rotateY: -12, rotateZ: -4, duration: 7.4 },
          { y: 15, rotateX: -8, rotateY: 13, rotateZ: 5, duration: 10.8 },
          { y: -9, rotateX: 4, rotateY: -8, rotateZ: -3, duration: 6.8 },
        ];

        items.forEach((el, i) => {
          const cfg = floats[i % floats.length];
          gsap.to(el, {
            y: cfg.y,
            rotateX: cfg.rotateX,
            rotateY: cfg.rotateY,
            rotateZ: cfg.rotateZ,
            duration: cfg.duration,
            ease: "sine.inOut",
            repeat: -1,
            yoyo: true,
            delay: i * 0.45,
          });
        });

        // Subtle mouse-driven 3D parallax via quickTo
        const movers = items.map((el, i) => {
          const depth = (i % 3) * 0.55 + 0.65;
          return {
            depth,
            xTo: gsap.quickTo(el, "x", { duration: 0.9, ease: "power3.out" }),
            yOffTo: gsap.quickTo(el, "marginTop", { duration: 0.9, ease: "power3.out" }),
          };
        });

        const onPointerMove = (e: PointerEvent) => {
          const nx = e.clientX / window.innerWidth - 0.5;
          const ny = e.clientY / window.innerHeight - 0.5;
          movers.forEach(({ depth, xTo, yOffTo }) => {
            xTo(nx * 24 * depth);
            yOffTo(ny * 18 * depth);
          });
        };

        window.addEventListener("pointermove", onPointerMove, { passive: true });
        return () => {
          window.removeEventListener("pointermove", onPointerMove);
        };
      }
      return undefined;
    }, root);

    return () => ctx.revert();
  }, []);

  useEffect(() => {
    const cluster = clusterRef.current;
    if (!cluster) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    gsap.to(cluster, {
      opacity: isActive ? 0.04 : 1,
      scale: isActive ? 0.94 : 1,
      y: isActive ? 18 : 0,
      duration: prefersReduced ? 0.01 : 0.6,
      ease: "power3.out",
      overwrite: "auto",
    });
  }, [isActive]);

  const setRef = (idx: number) => (el: HTMLDivElement | null) => {
    layerRefs.current[idx] = el;
  };

  return (
    <div ref={rootRef} className="backdrop-root" aria-hidden="true">
      <div className="backdrop-grid" />

      <div ref={clusterRef} className="backdrop-cluster">
        {/* Top-left: Academic Paper Sheet 1 */}
        <div ref={setRef(0)} className="obj obj-paper obj-tl">
          <div className="obj-accent-bar" />
          <div className="obj-header-row">
            <span className="obj-badge">arXiv:1706.03762</span>
            <span className="obj-tag">p. 3</span>
          </div>
          <div className="obj-title-line" />
          <div className="obj-cols">
            <div className="obj-col">
              <div className="obj-line w-full" />
              <div className="obj-line w-85" />
              <div className="obj-line w-full obj-cited" />
              <div className="obj-line w-70" />
              <div className="obj-line w-90" />
            </div>
            <div className="obj-col">
              <div className="obj-line w-80" />
              <div className="obj-line w-full" />
              <div className="obj-line w-65" />
              <div className="obj-line w-95" />
              <div className="obj-line w-75" />
            </div>
          </div>
        </div>

        {/* Top-right: Floating Equation Card */}
        <div ref={setRef(1)} className="obj obj-eq obj-tr">
          <div className="obj-header-row">
            <span className="obj-badge">[E2] eq. 1</span>
            <span className="obj-tag">attn</span>
          </div>
          <div className="obj-formula">
            softmax(QK<sup>T</sup> / √d<sub>k</sub>)V
          </div>
          <div className="obj-eq-sub">scaled dot-product attention</div>
        </div>

        {/* Bottom-left: Citation-Node Constellation SVG */}
        <div ref={setRef(2)} className="obj obj-graph obj-bl">
          <svg viewBox="0 0 210 120" fill="none" className="graph-svg">
            <path d="M28 84 L96 34 L176 58" stroke="rgba(28, 25, 23, 0.2)" strokeWidth="1.2" />
            <path d="M96 34 L134 94" stroke="rgba(28, 25, 23, 0.14)" strokeWidth="1" strokeDasharray="3 3" />
            <path d="M28 84 L134 94" stroke="rgba(28, 25, 23, 0.1)" strokeWidth="1" />
            <circle cx="28" cy="84" r="5" fill="#FAF7F2" stroke="#9A3412" strokeWidth="1.25" />
            <circle cx="96" cy="34" r="6" fill="#FAF7F2" stroke="#9A3412" strokeWidth="1.5" />
            <circle cx="176" cy="58" r="5" fill="#FAF7F2" stroke="#78716C" strokeWidth="1.25" />
            <circle cx="134" cy="94" r="4" fill="#FAF7F2" stroke="#78716C" strokeWidth="1" />
            <text x="16" y="106" fill="#57534E" fontSize="9" fontFamily="ui-monospace, monospace">E1</text>
            <text x="89" y="20" fill="#9A3412" fontSize="9" fontFamily="ui-monospace, monospace">E2</text>
            <text x="168" y="79" fill="#57534E" fontSize="9" fontFamily="ui-monospace, monospace">E4</text>
            <text x="128" y="112" fill="#78716C" fontSize="8" fontFamily="ui-monospace, monospace">p.8</text>
          </svg>
        </div>

        {/* Bottom-right: Academic Paper Sheet 2 */}
        <div ref={setRef(3)} className="obj obj-paper obj-paper-sm obj-br">
          <div className="obj-accent-bar" />
          <div className="obj-header-row">
            <span className="obj-badge">[E1] p. 3</span>
            <span className="obj-tag">table</span>
          </div>
          <div className="obj-cols">
            <div className="obj-col">
              <div className="obj-line w-full" />
              <div className="obj-line w-75 obj-cited" />
              <div className="obj-line w-90" />
              <div className="obj-line w-60" />
            </div>
            <div className="obj-col">
              <div className="obj-line w-85" />
              <div className="obj-line w-full" />
              <div className="obj-line w-70" />
              <div className="obj-line w-80" />
            </div>
          </div>
        </div>

        {/* Mid-right subtle distant card */}
        <div ref={setRef(4)} className="obj obj-chip obj-mr">
          <span className="obj-badge">[E4]</span>
          <span className="obj-chip-text">BLEU 28.4</span>
        </div>
      </div>
    </div>
  );
}
