### Q1: Human boundary in an RGB photo (no deep learning, no machine learning)

**Graph cut (default).** Draw a box around the person (or let it use the whole image minus a thin border).
Every pixel gets two costs: what it would cost to call it *person* and what it would cost to call it
*background*. These come from colour statistics of this one image (inside the box vs outside it). There is
also a cost for cutting between two neighbouring pixels, which is high when they look alike and low
across a strong colour edge:

$$E(L) = \sum_p D_p(L_p) + \lambda \sum_{(p,q)\ \text{neighbours}} [L_p \ne L_q]\, e^{-\beta \lVert I_p - I_q \rVert^2}$$

A minimum cut on a graph built from these costs gives the labelling with the smallest total energy, so the
outline settles on real edges. OpenCV's `grabCut` repeats this a few times, re-estimating the colour
statistics from the last cut. Then: opening to remove specks, keep the big blobs (a dark collar or belt
can split head and body), fill holes, trace the outer contour.

**Colour histogram (simplest).** Count the colours (in Lab) in a band around the border, or outside the
box. Each pixel's person score is how *rare* its colour is in the background, or
$p_\text{in}/(p_\text{in}+p_\text{bg})$ when there is a box. Otsu picks a threshold, hysteresis keeps weak
pixels only if they touch strong ones, morphology and the biggest blob give a coarse mask, and a marker
watershed pulls it onto the nearest strong edges.

### Q2: Human boundary in a thermal image

A person is usually warmer than the scene, so in a "white-hot" image they are brighter. Light blur,
CLAHE (local contrast equalisation), Otsu threshold, a *small* opening and closing (kept small so the gap
between the legs isn't glued shut), biggest blob, fill holes, then the same watershed snap.
For "black-hot" images, turn off **Hot is bright**.

### Comparing with SAM2

SAM2 runs in Colab on the same image with the same box prompt. Scores:

- IoU $= |A\cap B| / |A\cup B|$, Dice $= 2|A\cap B| / (|A|+|B|)$: how much the two areas agree.
- Boundary F: share of our boundary pixels within a few pixels of SAM2's (precision) and the other way
  round (recall), combined. Better at judging an *outline* than IoU, which a big torso dominates.
- Hausdorff: the single worst disagreement along the outline.

---

### Q3: Edges and regions in the Fourier (frequency) domain

**1. The transform.** For an image $f(x,y)$,

$$F(u,v)=\iint f(x,y)\,e^{-j2\pi(ux+vy)}\,dx\,dy,\qquad
f(x,y)=\iint F(u,v)\,e^{\,j2\pi(ux+vy)}\,du\,dv .$$

For an $M\times N$ digital image, $F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x,y)\,e^{-j2\pi(ux/M+vy/N)}$.
Low $(u,v)$ are slow changes (big flat regions); high $(u,v)$ are fast changes (edges, fine texture, noise).

**2. Convolution theorem.** If $g=f*h$, then

$$G(u,v)=\iint\!\!\iint f(\xi,\eta)\,h(x-\xi,y-\eta)\,e^{-j2\pi(ux+vy)}\,d\xi\,d\eta\,dx\,dy .$$

Substituting $x'=x-\xi,\ y'=y-\eta$ splits the exponential into $e^{-j2\pi(u\xi+v\eta)}e^{-j2\pi(ux'+vy')}$, so
the integral separates into $F(u,v)\,H(u,v)$. **Filtering is just multiplying the spectrum by $H$ and
transforming back**, which is how every step below works.

**3. Derivatives become multiplication (edges as gradients).** Differentiate the inverse transform under the integral:

$$\frac{\partial f}{\partial x}=\iint F(u,v)\,\frac{\partial}{\partial x}e^{j2\pi(ux+vy)}\,du\,dv
=\iint \big(j2\pi u\,F(u,v)\big)\,e^{j2\pi(ux+vy)}\,du\,dv$$

$$\Rightarrow\quad \mathcal F\{\partial f/\partial x\}=j2\pi u\,F(u,v),\qquad \mathcal F\{\partial f/\partial y\}=j2\pi v\,F(u,v).$$

An edge is where intensity changes fast, so the edge strength is the gradient magnitude
$|\nabla f|=\sqrt{f_x^2+f_y^2}$ and its direction is $\theta=\tan^{-1}(f_y/f_x)$.

*Noise.* $|j2\pi u|$ grows with frequency, so differentiating boosts high-frequency noise. Multiply by a
Gaussian low-pass first. The transform of $G_\sigma(x,y)=\frac{1}{2\pi\sigma^2}e^{-(x^2+y^2)/2\sigma^2}$ is
(completing the square in the exponent)

$$\hat G_\sigma(u,v)=e^{-2\pi^2\sigma^2(u^2+v^2)},$$

so the smoothed gradient is $\mathcal F^{-1}\{\,j2\pi u\,\hat G_\sigma F\,\}$ and $\mathcal F^{-1}\{\,j2\pi v\,\hat G_\sigma F\,\}$:
the derivative of a Gaussian, which is the first step of Canny.

*Link to Sobel / finite differences.* By the shift theorem $f(x+1)\leftrightarrow e^{j2\pi u/M}F$, so

$$f(x+1)-f(x)\ \leftrightarrow\ \big(e^{j2\pi u/M}-1\big)F = e^{j\pi u/M}\,2j\sin(\pi u/M)\,F\ \approx\ j2\pi\frac{u}{M}F\quad(\text{small }u),$$

i.e. the pixel difference *is* the derivative filter at low frequencies and rolls off at high ones.

**4. Laplacian and zero crossings.** Applying the derivative rule twice,

$$\mathcal F\{\nabla^2 f\}=(j2\pi u)^2F+(j2\pi v)^2F=-4\pi^2(u^2+v^2)\,F(u,v).$$

With smoothing, the Laplacian of Gaussian is $H_\text{LoG}(u,v)=-4\pi^2(u^2+v^2)\,e^{-2\pi^2\sigma^2(u^2+v^2)}$,
a band-pass (zero at DC, peak at radius $\rho=1/(\sqrt2\,\pi\sigma)$, dying off at high frequency).
Why zero crossings: a blurred step is $f(x)=\Phi(x/\sigma)$. Then $f'(x)=G_\sigma(x)$ peaks at the edge
and $f''(x)=-\tfrac{x}{\sigma^2}G_\sigma(x)$ changes sign exactly at $x=0$. So **edges are where
$\mathcal F^{-1}\{H_\text{LoG}F\}$ crosses zero** (Marr–Hildreth), with a small threshold on the jump to
ignore flat-area wiggles.

**5. High-pass filtering.** $H_\text{hp}=1-H_\text{lp}$ removes slow shading and keeps edges.
An *ideal* cut-off $H=1$ for $\sqrt{u^2+v^2}\le D_0$ has a sinc-like (jinc) kernel in space, so edges get
ringing echoes; Gaussian (or Butterworth $1/(1+(D/D_0)^{2n})$) filters fall off smoothly and don't ring.

**6. Regions.**

- *Low-pass then threshold.* $\mathcal F^{-1}\{\hat G_\sigma F\}$ keeps large uniform areas and wipes out
  texture and noise; thresholding it (e.g. Otsu) splits the image into regions. Larger $\sigma$ gives fewer, smoother regions.
- *Uneven lighting (homomorphic filtering).* Model $f=i\cdot r$ (illumination × reflectance). Then
  $\ln f=\ln i+\ln r$, and illumination is low-frequency, so a high-emphasis filter on $\mathcal F\{\ln f\}$
  followed by $\exp$ evens out lighting before thresholding, so one threshold works across the image.
- *Texture regions (band energy).* A Gabor filter is a Gaussian moved to centre frequency $(u_0,v_0)$:
  $g(x,y)=G_\sigma(x,y)e^{j2\pi(u_0x+v_0y)}\leftrightarrow \hat G_\sigma(u-u_0,v-v_0)$. Filtering with a bank
  of these (several frequencies and angles) and smoothing $|f*g_k|^2$ gives each pixel a vector of local
  band energies. Neighbouring pixels with similar vectors (e.g. same dominant band) form one region, and
  region boundaries are where that vector changes.

**7. In practice.** FFT costs $O(MN\log MN)$ no matter how big the filter is. The DFT treats the
image as wrapping around, so pad (or taper) the borders to avoid fake edges along the frame.
The **Fourier** tab runs all of this on your photo: gradient via $j2\pi u$, LoG zero crossings,
high-pass, and low-pass regions.
