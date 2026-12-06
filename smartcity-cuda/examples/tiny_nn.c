/* tiny_nn.c - the smallest neural network that teaches what INPUTS and WEIGHTS are.
 *
 * Question it learns: "is this pixel a lit RED traffic lamp?"
 *   input  = 3 numbers: the pixel's R, G, B (each 0.0 - 1.0)
 *   output = 1 number : probability it is a red lamp (0.0 - 1.0)
 *
 * Network: 3 inputs -> 3 hidden neurons -> 1 output neuron
 *          weights: 3x3 + 3 biases + 3x1 + 1 bias = 16 numbers
 *          (YOLOv8n has 3.2 MILLION of these.)
 *
 * Build and run (any computer, no GPU needed):
 *   gcc -O2 -std=c99 tiny_nn.c -o tiny_nn -lm && ./tiny_nn
 */
#include <math.h>
#include <stdio.h>

#define NIN 3
#define NHID 3

/* ---------- the 16 weights: this IS the model ---------- */
static double w1[NHID][NIN];  /* input  -> hidden: how much each colour matters to each hidden neuron */
static double b1[NHID];       /* hidden biases                                                         */
static double w2[NHID];       /* hidden -> output                                                      */
static double b2;             /* output bias                                                           */

/* deterministic random numbers, so every run prints the same */
static unsigned int seed = 12345;
static double rnd(void) { seed = seed * 1103515245u + 12345u; return ((seed >> 8) & 0xFFFF) / 65535.0; }

static double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }  /* squashes any number into 0..1 */

/* ---------- forward pass: inputs x weights -> output ---------- */
static double forward(const double x[NIN], double h[NHID], int verbose) {
    for (int j = 0; j < NHID; ++j) {
        double z = b1[j];
        for (int i = 0; i < NIN; ++i) z += w1[j][i] * x[i];  /* weighted sum */
        h[j] = sigmoid(z);
        if (verbose)
            printf("   hidden %d: z = %.2f + (%.2f*%.2f) + (%.2f*%.2f) + (%.2f*%.2f) = %6.2f -> sigmoid -> %.3f\n",
                   j, b1[j], w1[j][0], x[0], w1[j][1], x[1], w1[j][2], x[2], z, h[j]);
    }
    double z = b2;
    for (int j = 0; j < NHID; ++j) z += w2[j] * h[j];
    const double y = sigmoid(z);
    if (verbose)
        printf("   output  : z = %.2f + (%.2f*%.3f) + (%.2f*%.3f) + (%.2f*%.3f) = %6.2f -> sigmoid -> %.3f\n",
               b2, w2[0], h[0], w2[1], h[1], w2[2], h[2], z, y);
    return y;
}

/* ---------- the "teacher": the true answer for a training pixel ---------- */
static double label(const double x[NIN]) { return (x[0] > 0.6 && x[1] < 0.4 && x[2] < 0.4) ? 1.0 : 0.0; }

static void print_weights(const char* title) {
    printf("%s\n", title);
    for (int j = 0; j < NHID; ++j)
        printf("   hidden %d: w(R)=%6.2f  w(G)=%6.2f  w(B)=%6.2f  bias=%6.2f\n", j, w1[j][0], w1[j][1], w1[j][2], b1[j]);
    printf("   output  : w(h0)=%6.2f w(h1)=%6.2f w(h2)=%6.2f bias=%6.2f\n\n", w2[0], w2[1], w2[2], b2);
}

static void test(const char* name, double r, double g, double b, int verbose) {
    const double x[NIN] = {r, g, b};
    double h[NHID];
    if (verbose) printf("Input pixel '%s' = (R %.2f, G %.2f, B %.2f)\n", name, r, g, b);
    const double y = forward(x, h, verbose);
    printf("%s%-14s R %.2f G %.2f B %.2f  ->  P(red lamp) = %.3f  %s\n", verbose ? "   => " : "   ", name, r, g, b,
           y, y > 0.5 ? "RED LAMP" : "not red");
}

int main(void) {
    /* 1. Start with RANDOM weights: the network knows nothing yet. */
    for (int j = 0; j < NHID; ++j) {
        for (int i = 0; i < NIN; ++i) w1[j][i] = rnd() * 2 - 1;
        b1[j] = rnd() * 2 - 1;
        w2[j] = rnd() * 2 - 1;
    }
    b2 = rnd() * 2 - 1;
    print_weights("=== 1. Random weights (before training) ===");
    printf("Answers with random weights (just guessing):\n");
    test("red lamp", 1.00, 0.16, 0.16, 0);
    test("asphalt", 0.36, 0.37, 0.38, 0);

    /* 2. TRAINING: show many example pixels with the right answer, nudge every weight
          a little in the direction that reduces the error (gradient descent). */
    printf("\n=== 2. Training on 2000 random pixels, 300 rounds ===\n");
    enum { N = 2000 };
    static double X[N][NIN], Y[N];
    for (int n = 0; n < N; ++n) {
        if (n % 4 == 0) { X[n][0] = 0.6 + 0.4 * rnd(); X[n][1] = 0.4 * rnd(); X[n][2] = 0.4 * rnd(); } /* make sure red lamps appear */
        else for (int i = 0; i < NIN; ++i) X[n][i] = rnd();
        Y[n] = label(X[n]);
    }
    const double lr = 0.5;  /* learning rate: how big each nudge is */
    for (int epoch = 1; epoch <= 300; ++epoch) {
        double loss = 0;
        for (int n = 0; n < N; ++n) {
            double h[NHID];
            const double y = forward(X[n], h, 0);
            const double err = y - Y[n];
            loss += err * err;
            /* backpropagation: how much did each weight contribute to the error? */
            const double dz2 = err * y * (1 - y);
            for (int j = 0; j < NHID; ++j) {
                const double dz1 = dz2 * w2[j] * h[j] * (1 - h[j]);
                w2[j] -= lr * dz2 * h[j];
                for (int i = 0; i < NIN; ++i) w1[j][i] -= lr * dz1 * X[n][i];
                b1[j] -= lr * dz1;
            }
            b2 -= lr * dz2;
        }
        if (epoch == 1 || epoch % 50 == 0) printf("   round %3d  average error %.4f\n", epoch, loss / N);
    }

    /* 3. The weights are now LEARNED. They are the model. */
    print_weights("\n=== 3. Learned weights (after training) ===");

    /* 4. Use the model: one pixel in full detail, then several pixels. */
    printf("=== 4. Forward pass, every multiplication shown ===\n");
    test("red lamp", 1.00, 0.16, 0.16, 1);
    printf("\n=== 5. More pixels ===\n");
    test("red lamp", 1.00, 0.16, 0.16, 0);
    test("dim red", 0.70, 0.25, 0.20, 0);
    test("asphalt", 0.36, 0.37, 0.38, 0);
    test("green lamp", 0.24, 1.00, 0.47, 0);
    test("yellow lamp", 1.00, 0.78, 0.00, 0);
    test("sky", 0.59, 0.78, 0.91, 0);
    test("white line", 0.92, 0.92, 0.91, 0);
    return 0;
}
