// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
// Portions Copyright ESIEE (2009): from Pink (Michel Couprie, Gilles Bertrand), through pink26.

//! Red-black tree of Pink (mcrbt.c), reproduced operation for operation.
//!
//! The skeletons of Pink take their points from this tree. Equal keys go to
//! the right of the existing ones, so they leave in insertion order, until
//! the tree is full: Pink then builds a tree twice as large and inserts the
//! elements again in preorder (`RbtReAlloc`, `RbtTransRec`), which changes
//! the order of equal keys. To give the same skeletons as Pink, digitopo
//! keeps the same capacities and the same insertions, rotations and
//! deletions (Cormen, Leiserson, Rivest, as in mcrbt.c).
//!
//! Ported from pink26's copy of Pink (CeCILL v2.0). Pink's keys are
//! doubles, but the skeletons only store integers computed in int32, so
//! `i32` keys compare the same way. Links are `u32` indices: a node takes
//! 24 bytes instead of 48.

const NIL: u32 = 0;
const BLACK: bool = false;
const RED: bool = true;

#[derive(Clone, Copy)]
struct Node {
    key: i32,
    data: u32,
    left: u32,
    right: u32,
    parent: u32,
    color: bool,
}

const EMPTY: Node = Node {
    key: 0,
    data: 0,
    left: NIL,
    right: NIL,
    parent: NIL,
    color: BLACK,
};

/// Nodes indexed by `u32`; node 0 is the sentinel nil.
struct Arena(Vec<Node>);

impl std::ops::Index<u32> for Arena {
    type Output = Node;
    #[inline]
    fn index(&self, i: u32) -> &Node {
        &self.0[i as usize]
    }
}

impl std::ops::IndexMut<u32> for Arena {
    #[inline]
    fn index_mut(&mut self, i: u32) -> &mut Node {
        &mut self.0[i as usize]
    }
}

pub(crate) struct PinkTree {
    nodes: Arena,
    free: Vec<u32>,
    root: u32,
    capacity: usize,
    used: usize,
}

impl PinkTree {
    /// Empty tree holding `capacity` elements before its first reallocation.
    pub fn new(capacity: usize) -> Self {
        PinkTree {
            nodes: Arena(vec![EMPTY; capacity + 1]),
            // mcrbt_CreeRbtVide chains elements 1, 2, ..., capacity.
            free: (1..=capacity as u32).rev().collect(),
            root: NIL,
            capacity,
            used: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.root == NIL
    }

    pub fn insert(&mut self, key: i32, data: usize) {
        if self.free.is_empty() {
            self.reallocate();
        }
        self.used += 1;
        let z = self.free.pop().unwrap();
        self.nodes[z] = Node {
            key,
            data: data as u32,
            left: NIL,
            right: NIL,
            parent: NIL,
            color: RED,
        };
        // mcrbt_RbtInsertSimple
        let (mut y, mut x) = (NIL, self.root);
        while x != NIL {
            y = x;
            x = if key < self.nodes[x].key {
                self.nodes[x].left
            } else {
                self.nodes[x].right
            };
        }
        self.nodes[z].parent = y;
        if y == NIL {
            self.root = z;
        } else if key < self.nodes[y].key {
            self.nodes[y].left = z;
        } else {
            self.nodes[y].right = z;
        }
        self.insert_fixup(z);
    }

    fn insert_fixup(&mut self, mut x: u32) {
        while x != self.root && self.nodes[self.parent(x)].color == RED {
            let p = self.parent(x);
            let g = self.parent(p);
            if p == self.nodes[g].left {
                let uncle = self.nodes[g].right;
                if self.nodes[uncle].color == RED {
                    self.nodes[p].color = BLACK;
                    self.nodes[uncle].color = BLACK;
                    self.nodes[g].color = RED;
                    x = g;
                } else {
                    if x == self.nodes[p].right {
                        x = p;
                        self.rotate_left(x);
                    }
                    let p = self.parent(x);
                    let g = self.parent(p);
                    self.nodes[p].color = BLACK;
                    self.nodes[g].color = RED;
                    self.rotate_right(g);
                }
            } else {
                let uncle = self.nodes[g].left;
                if self.nodes[uncle].color == RED {
                    self.nodes[p].color = BLACK;
                    self.nodes[uncle].color = BLACK;
                    self.nodes[g].color = RED;
                    x = g;
                } else {
                    if x == self.nodes[p].left {
                        x = p;
                        self.rotate_right(x);
                    }
                    let p = self.parent(x);
                    let g = self.parent(p);
                    self.nodes[p].color = BLACK;
                    self.nodes[g].color = RED;
                    self.rotate_left(g);
                }
            }
        }
        let root = self.root;
        self.nodes[root].color = BLACK;
    }

    /// RbtReAlloc: a tree twice as large, filled again in preorder.
    fn reallocate(&mut self) {
        let mut larger = PinkTree::new(2 * self.capacity);
        let mut stack = vec![self.root];
        while let Some(x) = stack.pop() {
            if x == NIL {
                continue;
            }
            larger.insert(self.nodes[x].key, self.nodes[x].data as usize);
            // RbtTransRec visits the left subtree before the right one.
            stack.push(self.nodes[x].right);
            stack.push(self.nodes[x].left);
        }
        *self = larger;
    }

    fn parent(&self, x: u32) -> u32 {
        self.nodes[x].parent
    }

    fn rotate_left(&mut self, x: u32) {
        let y = self.nodes[x].right;
        self.nodes[x].right = self.nodes[y].left;
        if self.nodes[y].left != NIL {
            let l = self.nodes[y].left;
            self.nodes[l].parent = x;
        }
        self.nodes[y].parent = self.nodes[x].parent;
        let p = self.nodes[x].parent;
        if p == NIL {
            self.root = y;
        } else if x == self.nodes[p].left {
            self.nodes[p].left = y;
        } else {
            self.nodes[p].right = y;
        }
        self.nodes[y].left = x;
        self.nodes[x].parent = y;
    }

    fn rotate_right(&mut self, x: u32) {
        let y = self.nodes[x].left;
        self.nodes[x].left = self.nodes[y].right;
        if self.nodes[y].right != NIL {
            let r = self.nodes[y].right;
            self.nodes[r].parent = x;
        }
        self.nodes[y].parent = self.nodes[x].parent;
        let p = self.nodes[x].parent;
        if p == NIL {
            self.root = y;
        } else if x == self.nodes[p].right {
            self.nodes[p].right = y;
        } else {
            self.nodes[p].left = y;
        }
        self.nodes[y].right = x;
        self.nodes[x].parent = y;
    }

    fn minimum(&self, mut x: u32) -> u32 {
        while self.nodes[x].left != NIL {
            x = self.nodes[x].left;
        }
        x
    }

    /// Key of the minimum (mcrbt_RbtMinLevel). The tree must not be empty.
    pub fn min_key(&self) -> i32 {
        self.nodes[self.minimum(self.root)].key
    }

    /// Removes the minimum and returns its data (mcrbt_RbtPopMin).
    pub fn pop_min(&mut self) -> usize {
        let z = self.minimum(self.root);
        // mcrbt_RbtDeleteAux with z the minimum: z has no left child, so d = z.
        let c = self.nodes[z].right;
        let p = self.nodes[z].parent;
        self.nodes[c].parent = p; // also on the sentinel, as in Pink
        if p == NIL {
            self.root = c;
        } else if z == self.nodes[p].left {
            self.nodes[p].left = c;
        } else {
            self.nodes[p].right = c;
        }
        if self.nodes[z].color == BLACK {
            self.delete_fixup(c);
        }
        self.free.push(z);
        self.used -= 1;
        self.nodes[z].data as usize
    }

    fn delete_fixup(&mut self, mut x: u32) {
        while x != self.root && self.nodes[x].color == BLACK {
            let p = self.parent(x);
            if x == self.nodes[p].left {
                let mut s = self.nodes[p].right;
                if self.nodes[s].color == RED {
                    self.nodes[s].color = BLACK;
                    self.nodes[p].color = RED;
                    self.rotate_left(p);
                    s = self.nodes[self.parent(x)].right;
                }
                let (sl, sr) = (self.nodes[s].left, self.nodes[s].right);
                if self.nodes[sl].color == BLACK && self.nodes[sr].color == BLACK {
                    self.nodes[s].color = RED;
                    x = self.parent(x);
                } else {
                    if self.nodes[sr].color == BLACK {
                        self.nodes[sl].color = BLACK;
                        self.nodes[s].color = RED;
                        self.rotate_right(s);
                        s = self.nodes[self.parent(x)].right;
                    }
                    let p = self.parent(x);
                    self.nodes[s].color = self.nodes[p].color;
                    self.nodes[p].color = BLACK;
                    let sr = self.nodes[s].right;
                    self.nodes[sr].color = BLACK;
                    self.rotate_left(p);
                    x = self.root;
                }
            } else {
                let mut s = self.nodes[p].left;
                if self.nodes[s].color == RED {
                    self.nodes[s].color = BLACK;
                    self.nodes[p].color = RED;
                    self.rotate_right(p);
                    s = self.nodes[self.parent(x)].left;
                }
                let (sl, sr) = (self.nodes[s].left, self.nodes[s].right);
                if self.nodes[sr].color == BLACK && self.nodes[sl].color == BLACK {
                    self.nodes[s].color = RED;
                    x = self.parent(x);
                } else {
                    if self.nodes[sl].color == BLACK {
                        self.nodes[sr].color = BLACK;
                        self.nodes[s].color = RED;
                        self.rotate_left(s);
                        s = self.nodes[self.parent(x)].left;
                    }
                    let p = self.parent(x);
                    self.nodes[s].color = self.nodes[p].color;
                    self.nodes[p].color = BLACK;
                    let sl = self.nodes[s].left;
                    self.nodes[sl].color = BLACK;
                    self.rotate_right(p);
                    x = self.root;
                }
            }
        }
        self.nodes[x].color = BLACK;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pops_in_key_order_and_equal_keys_in_insertion_order_before_reallocation() {
        let mut tree = PinkTree::new(100);
        let keys = [5, 3, 5, 1, 3, 5, 2];
        for (i, &k) in keys.iter().enumerate() {
            tree.insert(k, i);
        }
        let order: Vec<usize> =
            std::iter::from_fn(|| (!tree.is_empty()).then(|| tree.pop_min())).collect();
        assert_eq!(order, vec![3, 6, 1, 4, 0, 2, 5]);
    }

    #[test]
    fn keys_stay_sorted_through_reallocations() {
        let mut tree = PinkTree::new(4);
        let mut state = 7u64;
        let mut popped = Vec::new();
        for i in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            tree.insert((state >> 59) as i32, i);
            if i % 3 == 0 {
                popped.push(tree.min_key());
                tree.pop_min();
            }
        }
        let mut last = i32::MIN;
        while !tree.is_empty() {
            let k = tree.min_key();
            assert!(k >= last);
            last = k;
            tree.pop_min();
        }
        assert!(popped.len() > 600);
    }
}
