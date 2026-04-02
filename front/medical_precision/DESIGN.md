# Design System Document: Medical Precision & High-End Editorial

## 1. Overview & Creative North Star: "The Clinical Architect"
This design system moves away from the sterile, template-driven aesthetic of traditional medical apps. Our Creative North Star is **"The Clinical Architect"**—a philosophy that balances the unwavering authority of a medical professional with the sophisticated, breathing space of a high-end architectural journal.

We achieve this by breaking the "boxed-in" grid. Instead of rigid lines, we use **intentional asymmetry, expansive white space, and tonal depth** to guide the user's eye. The interface shouldn't feel like a form to be filled; it should feel like a premium, guided consultation. We use high-contrast typography scales and overlapping "glass" layers to create an environment that feels both cutting-edge and deeply trustworthy.

---

## 2. Color Strategy: Depth Over Borders

The palette is anchored in `#003D4D` (Primary Container), a deep, intellectual teal that evokes the quiet confidence of the deep ocean. 

### The "No-Line" Rule
**Strict Mandate:** Designers are prohibited from using 1px solid borders for sectioning. 
Structure is defined through **Tonal Transitions**. Use background color shifts (e.g., a `surface-container-low` section sitting on a `surface` background) to define boundaries. This creates a seamless, "molded" look rather than a fragmented one.

### Surface Hierarchy & Nesting
Treat the UI as a series of physical layers. Use the `surface-container` tiers to create "nested" importance:
- **Base Layer:** `surface` (#f6fafa) for the primary canvas.
- **Content Blocks:** `surface-container-low` (#f0f4f4) for secondary information.
- **High-Focus Elements:** `surface-container-lowest` (#ffffff) for primary cards to create a subtle, natural lift.

### The "Glass & Gradient" Rule
For floating AI elements or navigation bars, use **Glassmorphism**:
- **Token:** `surface` at 70% opacity + 20px Backdrop Blur.
- **Signature Gradient:** For primary CTAs, use a linear gradient from `primary` (#002631) to `primary_container` (#003D4D) at a 135-degree angle. This adds "visual soul" and prevents the interface from feeling flat.

---

## 3. Typography: The Editorial Voice

We utilize **Manrope** not just as a font, but as a brand signifier. By leveraging its variable weight axis, we create a clear hierarchy that mirrors high-end medical journals.

*   **Display (Large/Mid):** `display-lg` (3.5rem) / `display-md` (2.75rem). Use **ExtraBold (800)** for key diagnostic numbers or AI status. These should feel monumental and authoritative.
*   **Headlines:** `headline-lg` (2.0rem). Use **SemiBold (600)**. Allow for generous tracking (-0.02em) to maintain a modern, "tight" editorial feel.
*   **Body Copy:** `body-lg` (1.0rem). Use **Medium (500)** for readability. In medical contexts, clarity is paramount; never go below 400 weight for body text.
*   **Labels:** `label-md` (0.75rem). Use **Bold (700)** and Uppercase for category tags (e.g., "DIAGNOSIS," "OXYGEN LEVEL") to provide a "metadata" feel.

---

## 4. Elevation & Depth: Tonal Layering

Shadows and lines are relics of the past. In this system, depth is biological and ambient.

*   **The Layering Principle:** Place a `surface-container-lowest` card on a `surface-container-low` background. The 2-bit difference in tone provides enough contrast for the eye to perceive depth without visual clutter.
*   **Ambient Shadows:** When a card must "float" (e.g., a chatbot message bubble), use an extra-diffused shadow: `box-shadow: 0 12px 32px rgba(0, 78, 99, 0.06);`. Note the use of a tinted shadow (using the Primary color) instead of neutral grey to maintain tonal harmony.
*   **The "Ghost Border" Fallback:** If accessibility requires a stroke, use the `outline-variant` (#c0c8cc) at **15% opacity**. It should be felt, not seen.
*   **Rounding:** All primary containers use the **12px (`lg`)** rounding scale to soften the precision of the medical data, making the AI feel approachable.

---

## 5. Signature Components

### The AI Chat Bubble (The Hero Component)
- **User Side:** `primary_container` (#003D4D) background with `on_primary` text. No shadow.
- **AI Side:** `surface_container_lowest` (#ffffff) with a `0.5rem` (`DEFAULT`) radius, except for the bottom-left corner which remains sharp (0px).
- **Detail:** Use a subtle `tertiary` (#002724) accent line (2px wide) on the left side of AI responses to denote "System Precision."

### Interactive Cards
- **Restriction:** No divider lines. Use `spacing-6` (1.5rem) to separate content blocks within the card.
- **State:** On hover, transition from `surface-container-lowest` to `surface-bright` and increase the ambient shadow opacity from 6% to 10%.

### Buttons (The Precision Triggers)
- **Primary:** Gradient fill (`primary` to `primary_container`). `12px` roundedness. Text weight: **Bold (700)**.
- **Tertiary (Ghost):** No background or border. Use `on_surface_variant` (#41484b) with an icon. Interaction is shown via a subtle `surface-variant` circular ripple.

### Breathing Inputs
- **Text Fields:** Use `surface-container-highest` (#dfe3e3) for the input background. Remove the bottom border. When focused, shift the background to `primary_fixed_dim` (#9ecee1) at 20% opacity.

---

## 6. Do’s and Don’ts

### Do:
- **Do** use asymmetric layouts. Align a headline to the left and the supporting body text to a 60% width column to create an editorial feel.
- **Do** use `secondary` (#006972) for positive health indicators (e.g., "Normal Breathing Rate").
- **Do** leverage the `surface-tint` (#356476) at very low opacities (3-5%) for large background decorative elements to break up flat whites.

### Don’t:
- **Don't** use black (#000000) for text. Use `on_surface` (#181c1d) for a softer, more premium contrast.
- **Don't** use standard 1px dividers between list items. Use a `1.5rem` vertical gap and a subtle background shift.
- **Don't** use high-saturation reds for errors. Use the sophisticated `error` (#ba1a1a) token sparingly to maintain the "Sanctuary" vibe.

---

**Director's Final Note:** 
Remember, we are designing for a user who may be anxious about their health. The UI must feel like a "Sanctuary"—quiet, organized, and infinitely precise. Every pixel of white space is a breath of air. Protect it.