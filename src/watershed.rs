// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Topological watershed of grey-level images (2D and 3D).
//!
//! M. Couprie, L. Najman, G. Bertrand, "Quasi-linear algorithms for the
//! topological watershed", JMIV 22(2-3), 2005; G. Bertrand, "On topological
//! watersheds", JMIV 22(2-3), 2005.
//!
//! As in pink26, the algorithm of Pink (lwshedtopo.c) runs on the inverted
//! image `255 - v` and spreads its maxima: W-constructible points are raised
//! to the level of the lowest common ancestor, in the component tree, of the
//! components of their higher neighbours. To give the same result point by
//! point, digitopo keeps Pink's order: a hierarchical FIFO queue, Pink's
//! neighbour order (`voisin`, `voisin6`, `voisin18`, `voisin26`), the choice
//! of the first component (`TrouveComposantes`), the tree reductions
//! (`reconsTree`, `compressTree`) and pink26's second pass, which tests
//! every point after Pink's loop. The component tree is canonical (one node
//! per level and connected component of an upper level set), so its nodes
//! are the same as Pink's whatever the algorithm that builds it.
//!
//! The image has no frame: a neighbour outside the array does not exist.
//! These details were read in pink26's copy of Pink (CeCILL v2.0).

use std::collections::VecDeque;

const NDG_MAX: u8 = 255;

/// Neighbour offsets (dz, dy, dx) in Pink's order for a connectivity.
fn pink_neighbours(connectivity: u32) -> Vec<(i32, i32, i32)> {
    // voisin: E, NE, N, NW, W, SW, S, SE (dy = -1 is north).
    let plane: [(i32, i32); 8] = [
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];
    let faces: [(i32, i32); 4] = [(0, 1), (-1, 0), (0, -1), (1, 0)]; // E, N, W, S
    let in_plane = |dz: i32, list: &[(i32, i32)]| {
        list.iter()
            .map(move |&(dy, dx)| (dz, dy, dx))
            .collect::<Vec<_>>()
    };
    match connectivity {
        4 => in_plane(0, &faces),
        8 => in_plane(0, &plane),
        6 => {
            let mut n = in_plane(0, &faces);
            n.extend([(-1, 0, 0), (1, 0, 0)]); // DEVANT (-plane), DERRIERE (+plane)
            n
        }
        18 => {
            let mut n = in_plane(1, &faces);
            n.push((1, 0, 0));
            n.extend(in_plane(0, &plane));
            n.extend(in_plane(-1, &faces));
            n.push((-1, 0, 0));
            n
        }
        26 => {
            let mut n = in_plane(1, &plane);
            n.push((1, 0, 0));
            n.extend(in_plane(0, &plane));
            n.extend(in_plane(-1, &plane));
            n.push((-1, 0, 0));
            n
        }
        _ => panic!("connectivity {connectivity} is not defined"),
    }
}

/// Grid of the image (depth 1 in 2D) and the neighbours of its points.
struct Grid {
    depth: usize,
    rows: usize,
    columns: usize,
    neighbours: Vec<(i32, i32, i32)>,
}

impl Grid {
    fn new(shape: &[usize], connectivity: u32) -> Self {
        let (depth, rows, columns) = match shape.len() {
            2 => (1, shape[0], shape[1]),
            3 => (shape[0], shape[1], shape[2]),
            _ => panic!("the watershed is defined in 2D and 3D"),
        };
        Grid {
            depth,
            rows,
            columns,
            neighbours: pink_neighbours(connectivity),
        }
    }

    /// Calls `f(y)` for every neighbour y of x inside the image, in Pink's order.
    #[inline]
    fn for_each_neighbour(&self, x: usize, mut f: impl FnMut(usize)) {
        let plane = self.rows * self.columns;
        let (z, y, c) = (
            (x / plane) as i32,
            ((x % plane) / self.columns) as i32,
            (x % self.columns) as i32,
        );
        for &(dz, dy, dx) in &self.neighbours {
            let (nz, ny, nc) = (z + dz, y + dy, c + dx);
            if nz >= 0
                && ny >= 0
                && nc >= 0
                && (nz as usize) < self.depth
                && (ny as usize) < self.rows
                && (nc as usize) < self.columns
            {
                f((nz as usize * self.rows + ny as usize) * self.columns + nc as usize);
            }
        }
    }
}

/// Component tree of the upper level sets (max-tree), with Pink's fields.
struct Tree {
    level: Vec<u8>,
    father: Vec<i64>, // -1 for the root
    sons: Vec<Vec<usize>>,
    /// Number of sons; -2: removed by `recons_tree`, -3: removed by `compress_tree`.
    nbsons: Vec<i64>,
    root: usize,
}

/// Builds the canonical max-tree and the map point -> node (Berger et al. 2007).
fn max_tree(f: &[u8], grid: &Grid) -> (Tree, Vec<usize>) {
    let n = f.len();
    // Points by decreasing level (counting sort, stable).
    let mut count = [0usize; 257];
    for &v in f {
        count[NDG_MAX as usize - v as usize + 1] += 1;
    }
    for k in 1..257 {
        count[k] += count[k - 1];
    }
    let mut order = vec![0usize; n];
    for (i, &v) in f.iter().enumerate() {
        let slot = &mut count[NDG_MAX as usize - v as usize];
        order[*slot] = i;
        *slot += 1;
    }
    const NONE: usize = usize::MAX;
    let mut parent = vec![NONE; n];
    let mut zpar = vec![NONE; n];
    fn find(zpar: &mut [usize], mut x: usize) -> usize {
        let mut root = x;
        while zpar[root] != root {
            root = zpar[root];
        }
        while zpar[x] != root {
            let next = zpar[x];
            zpar[x] = root;
            x = next;
        }
        root
    }
    let mut neighbours = Vec::with_capacity(26);
    for &p in &order {
        parent[p] = p;
        zpar[p] = p;
        neighbours.clear();
        grid.for_each_neighbour(p, |q| neighbours.push(q));
        for &q in &neighbours {
            if zpar[q] != NONE {
                let r = find(&mut zpar, q);
                if r != p {
                    parent[r] = p;
                    zpar[r] = p;
                }
            }
        }
    }
    // Canonical form: every point points to the canonical point of its node.
    for &p in order.iter().rev() {
        let q = parent[p];
        if f[parent[q]] == f[q] {
            parent[p] = parent[q];
        }
    }
    // Nodes: the canonical points (the root, or a parent at another level).
    let mut node_of = vec![NONE; n];
    let mut level = Vec::new();
    for &p in order.iter().rev() {
        if parent[p] == p || f[parent[p]] != f[p] {
            node_of[p] = level.len();
            level.push(f[p]);
        }
    }
    let nodes = level.len();
    let mut father = vec![-1i64; nodes];
    let mut sons = vec![Vec::new(); nodes];
    let mut root = 0;
    for p in 0..n {
        if node_of[p] != NONE {
            if parent[p] == p {
                root = node_of[p];
            } else {
                let up = node_of[parent[p]];
                father[node_of[p]] = up as i64;
                sons[up].push(node_of[p]);
            }
        }
    }
    let map: Vec<usize> = (0..n)
        .map(|p| {
            if node_of[p] != NONE {
                node_of[p]
            } else {
                node_of[parent[p]]
            }
        })
        .collect();
    let nbsons = sons.iter().map(|s| s.len() as i64).collect();
    (
        Tree {
            level,
            father,
            sons,
            nbsons,
            root,
        },
        map,
    )
}

impl Tree {
    /// reconsTree: removes the leaves without a marker, up to their first
    /// marked ancestor, and maps their points to that ancestor.
    fn recons_tree(&mut self, map: &mut [usize], markers: &[bool]) {
        let nodes = self.level.len();
        let mut marked = vec![false; nodes];
        for (i, &m) in markers.iter().enumerate() {
            if m {
                marked[map[i]] = true;
            }
        }
        for d in 0..nodes {
            if self.nbsons[d] == 0 && marked[d] {
                let mut c = self.father[d];
                while c != -1 && !marked[c as usize] {
                    marked[c as usize] = true;
                    c = self.father[c as usize];
                }
            }
        }
        let mut moved = vec![usize::MAX; nodes];
        for d in 0..nodes {
            if self.nbsons[d] == 0 && !marked[d] {
                let mut c = self.father[d] as usize;
                while !marked[c] {
                    c = self.father[c] as usize;
                }
                let mut e = d;
                while e != c && self.nbsons[e] != -2 {
                    if self.father[e] == c as i64 {
                        if let Some(k) = self.sons[c].iter().position(|&s| s == e) {
                            self.sons[c].remove(k);
                            self.nbsons[c] -= 1;
                        }
                    }
                    moved[e] = c;
                    self.nbsons[e] = -2;
                    e = self.father[e] as usize;
                }
            }
        }
        for i in 0..map.len() {
            if self.nbsons[map[i]] == -2 {
                map[i] = moved[map[i]];
            }
        }
    }

    /// compressTree: removes the nodes with exactly one son (except the root);
    /// their points are mapped to that son, their grey level is kept.
    fn compress_tree(&mut self, map: &mut [usize]) {
        let nodes = self.level.len();
        let mut flags = vec![false; nodes];
        let mut moved = vec![usize::MAX; nodes];
        for d in 0..nodes {
            if self.nbsons[d] == 0 {
                let mut c = self.father[d];
                while c != -1 && !flags[c as usize] {
                    let cu = c as usize;
                    if self.nbsons[cu] == 1 && self.father[cu] != -1 {
                        let f = self.father[cu] as usize;
                        let e = self.sons[cu][0];
                        if let Some(slot) = self.sons[f].iter_mut().find(|s| **s == cu) {
                            *slot = e;
                        }
                        self.father[e] = f as i64;
                        self.nbsons[cu] = -3;
                        moved[cu] = e;
                    }
                    flags[cu] = true;
                    c = self.father[cu];
                }
            }
        }
        for m in map.iter_mut() {
            if self.nbsons[*m] == -3 {
                *m = moved[*m];
            }
        }
    }

    fn depths(&self) -> Vec<u32> {
        let mut depth = vec![0u32; self.level.len()];
        let mut stack = vec![self.root];
        while let Some(x) = stack.pop() {
            for &s in &self.sons[x] {
                depth[s] = depth[x] + 1;
                stack.push(s);
            }
        }
        depth
    }

    fn lca(&self, depth: &[u32], mut a: usize, mut b: usize) -> usize {
        while depth[a] > depth[b] {
            a = self.father[a] as usize;
        }
        while depth[b] > depth[a] {
            b = self.father[b] as usize;
        }
        while a != b {
            a = self.father[a] as usize;
            b = self.father[b] as usize;
        }
        a
    }

    fn is_leaf(&self, c: usize) -> bool {
        self.nbsons[c] == 0
    }
}

/// Pink's hierarchical queue (mcfahsalembier.c): FIFO within a level, lowest level first.
struct Fahs {
    queues: Vec<VecDeque<usize>>,
    level: usize,
    used: usize,
}

impl Fahs {
    fn new() -> Self {
        Fahs {
            queues: (0..256).map(|_| VecDeque::new()).collect(),
            level: 0,
            used: 0,
        }
    }
    fn push(&mut self, x: usize, level: usize) {
        if self.used == 0 || level < self.level {
            self.level = level;
        }
        self.used += 1;
        self.queues[level].push_back(x);
    }
    fn pop(&mut self) -> Option<usize> {
        if self.used == 0 {
            return None;
        }
        let x = self.queues[self.level].pop_front().unwrap();
        self.used -= 1;
        if self.queues[self.level].is_empty() {
            while self.level < 255 && self.queues[self.level].is_empty() {
                self.level += 1;
            }
        }
        Some(x)
    }
}

/// Pink's Watershed(), with pink26's second pass. `f` is the inverted image.
fn watershed(f: &mut [u8], grid: &Grid, tree: &Tree, map: &mut [usize]) {
    let n = f.len();
    let depth = tree.depths();
    let mut massif: Vec<bool> = map.iter().map(|&c| tree.is_leaf(c)).collect();
    let mut queued = vec![false; n];
    let mut fahs = Fahs::new();
    let key = |v: u8| (NDG_MAX - v) as usize;
    for i in 0..n {
        let mut flag = false;
        grid.for_each_neighbour(i, |y| flag |= massif[y]);
        if flag {
            queued[i] = true;
            fahs.push(i, key(f[i]));
        }
    }
    let mut components = Vec::with_capacity(26);
    let mut neighbours = Vec::with_capacity(26);
    for pass in 0..2 {
        if pass == 1 {
            for i in 0..n {
                if !massif[i] {
                    queued[i] = true;
                    fahs.push(i, key(f[i]));
                }
            }
        }
        while let Some(x) = fahs.pop() {
            queued[x] = false;
            // TrouveComposantes: components of the higher neighbours, one of
            // the highest first.
            neighbours.clear();
            grid.for_each_neighbour(x, |y| neighbours.push(y));
            let maxval = neighbours.iter().map(|&y| f[y]).fold(f[x], u8::max);
            if maxval == f[x] {
                continue;
            }
            components.clear();
            components.push(usize::MAX);
            let mut first = true;
            for &y in &neighbours {
                if f[y] > f[x] {
                    if first && f[y] == maxval {
                        components[0] = map[y];
                        first = false;
                    } else {
                        components.push(map[y]);
                    }
                }
            }
            // W_Constructible
            let mut c = components[0];
            for &t in &components[1..] {
                let ancestor = tree.lca(&depth, c, t);
                if ancestor != t {
                    c = ancestor;
                }
            }
            let level = tree.level[c];
            if level <= f[x] {
                continue;
            }
            f[x] = level;
            map[x] = c;
            if tree.is_leaf(c) {
                massif[x] = true;
            }
            for &y in &neighbours {
                if !massif[y] && !queued[y] {
                    queued[y] = true;
                    fahs.push(y, key(f[y]));
                }
            }
        }
    }
}

/// Topological watershed: the image lowered as much as possible without
/// merging, creating or removing a lake at any level (pink26's result).
pub fn topological_watershed(image: &[u8], shape: &[usize], connectivity: u32) -> Vec<u8> {
    let grid = Grid::new(shape, connectivity);
    let mut f: Vec<u8> = image.iter().map(|&v| NDG_MAX - v).collect();
    let (mut tree, mut map) = max_tree(&f, &grid);
    tree.compress_tree(&mut map);
    watershed(&mut f, &grid, &tree, &mut map);
    map.iter().map(|&c| NDG_MAX - tree.level[c]).collect()
}

/// Watershed lines from markers: `true` outside the basins of the markers.
pub fn watershed_lines(
    image: &[u8],
    markers: &[bool],
    shape: &[usize],
    connectivity: u32,
) -> Vec<bool> {
    let grid = Grid::new(shape, connectivity);
    let mut f: Vec<u8> = image.iter().map(|&v| NDG_MAX - v).collect();
    // Pink imposes the markers at the highest level of the inverted image.
    for (v, &m) in f.iter_mut().zip(markers) {
        if m {
            *v = NDG_MAX;
        }
    }
    let (mut tree, mut map) = max_tree(&f, &grid);
    tree.recons_tree(&mut map, markers);
    tree.compress_tree(&mut map);
    for (v, &c) in f.iter_mut().zip(&map) {
        *v = tree.level[c];
    }
    watershed(&mut f, &grid, &tree, &mut map);
    map.iter().map(|&c| !tree.is_leaf(c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_basins_keep_their_crest() {
        let row = [0u8, 50, 100, 200, 100, 50, 0];
        let image: Vec<u8> = row.iter().chain(row.iter()).copied().collect();
        let result = topological_watershed(&image, &[2, 7], 4);
        assert_eq!(&result[..7], &[0, 0, 0, 200, 0, 0, 0]);
        let mut markers = vec![false; 14];
        markers[0] = true;
        markers[6] = true;
        let lines = watershed_lines(&image, &markers, &[2, 7], 4);
        assert_eq!(
            &lines[..7],
            &[false, false, false, true, false, false, false]
        );
    }

    #[test]
    fn a_constant_image_is_unchanged_and_has_no_line() {
        let image = vec![7u8; 12];
        assert_eq!(topological_watershed(&image, &[3, 4], 8), image);
        let mut markers = vec![false; 12];
        markers[0] = true;
        assert!(
            watershed_lines(&image, &markers, &[3, 4], 8)
                .iter()
                .all(|&l| !l)
        );
    }
}
